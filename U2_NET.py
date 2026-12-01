import torch 
import torch.nn as nn 
import torch.nn.functional as F
   
"""
    Now we are using loop structure to make RSU block so that we can easily make all RSU blocks RSU7,RSU5 etc
"""

class RSU(nn.Module):
    """
        net_c means the channels for the sub net layers
        
        concept : 
            (1): In RSU block the Conv_in captures the local features and the encoder and decoders
            captures the  multi-scale features (ranging from medium-local to global within current resolution) 
            due to high receptive field, at end these high and low level features are added and sended to next RSU block
             
            (2): In U2-NET the features (global and local) are captured at all resolutions 
            (shape of volumes) using RSU blocks.
            (3): flow is like :
                o shrink resolution(height and width) -> capture features
                o Again shrink resolution(height and width) -> capture features
                ...... do it again and again to reach bottle neck 
                o Then start decoding the bottle neck volume or say encodings, and segment the
                   image using features extracted at all resolution ( encodings) via skip connections
    """
    
    def __init__(self,height:int,in_c:int,net_c:int,out_c:int):
        super().__init__()
        assert height>=4
        self.height = height
        
        self.conv_in = self.CONV(in_c,out_c,1,1)
        
        # encoders
        self.encoders = nn.ModuleList()
        self.encoders.append(self.CONV(out_c,net_c,1,1))
        for _ in range(height-2): # (height-2) because we already added the first encoder layer and also the bridge layer (diluted conv) will be added separately
            self.encoders.append(self.CONV(net_c,net_c,1,1))
            
        self.pool = nn.MaxPool2d(2,2,ceil_mode=True)
        self.bridge = self.CONV(net_c,net_c,2,2)
        
        # decoders 
        self.decoders = nn.ModuleList()
        
        for _ in range(height-2): # again bridge layer not included and last decoder will be added separarteely because it is different 
            
            # now we increase the decoder input channels two times the net_c (net_c*2) because in skip connection 
            # we are concatenating the encoder layer volume with the decoder layer output volume (in
            # first decoder layer we are concatening the output of bottle_neck region last encoder
            # layer with decoder 1), so due to this the input volume to decoder layer will increase
            # two times.
            # but after this we will generate output of net_c channels then again make them net_c
            # means decoder input two time net_c channels and generate the output of net_c channels
                    
            self.decoders.append(self.CONV(net_c*2,net_c,1,1))
            
        self.final = self.CONV(net_c*2,out_c,1,1) # last layer will produce channels same as conv_in and then we add them 
             
    def CONV (self,in_c,out_c,pad,dilation):
        return nn.Sequential(
            nn.Conv2d(in_c,out_c,3,padding=pad,dilation=dilation),
            nn.BatchNorm2d(out_c),# specifying out_c features and 2d batch norm should apply for every weight (accross height width and channel)
            nn.ReLU(inplace=True)
        )
    
    def upsample(self, src, tar):
        return F.interpolate(src, size=tar.shape[2:], mode='bilinear', align_corners=False)
        
    def forward (self,x):
        conv_out = self.conv_in(x)
        
        encoder_out = conv_out # Reason for setting intial encoder output to conv_out is below code
        encoder_outs =[]
        for i,layer in enumerate(self.encoders):
            encoder_out = layer(encoder_out) # as we are overwriting the encoder_out and for first layer the input should be output of conv_in, thats why we set the encoder_output to conv_out, now the first layer will get conv_out as input,after this every layer will get output of previous layer as input
            encoder_outs.append(encoder_out) # storing outputs of encoder before downsampling for skip connection
            if i < len(self.encoders)-1:
                encoder_out = self.pool(encoder_out)
            
        bridge_out = self.bridge(encoder_out)
        
        decoder_out = bridge_out
        for i,layer in enumerate(self.decoders):
            skip = encoder_outs[-(i+1)] # bacwardly accessing the Encoders outputs stored above  
            
            if i != 0:
                decoder_out = self.upsample(decoder_out,skip)
                
            decoder_out = layer(torch.cat((decoder_out,skip),dim=1))
            """
            flow of decoder computation is upsample => concatenate => decoder layer
            """
        decoder_out = self.upsample(decoder_out,encoder_outs[0]) # up sampling before final layer
        final_decoder_out = self.final(torch.cat((decoder_out,encoder_outs[0]),dim=1))
        
        return final_decoder_out+conv_out
       
class RSU4F(nn.Module):
    """RSU-4F block: uses dilated convolutions instead of pooling/upsampling."""
    def __init__(self, in_c, net_c, out_c):
        super().__init__()
        self.conv_in = self.CONV(in_c, out_c, pad=1)

        # Encoder (increasing dilation: 1 -> 2 -> 4)
        self.enc1 = self.CONV(out_c, net_c, pad=1, dilate=1)
        self.enc2 = self.CONV(net_c, net_c, pad=2, dilate=2)
        self.enc3 = self.CONV(net_c, net_c, pad=4, dilate=4)

        # Bridge (dilation: 8)
        self.bridge = self.CONV(net_c, net_c, pad=8, dilate=8)

        # Decoder (decreasing dilation: 4 -> 2 -> 1)
        self.dec3 = self.CONV(net_c * 2, net_c, pad=4, dilate=4)
        self.dec2 = self.CONV(net_c * 2, net_c, pad=2, dilate=2)
        self.dec1 = self.CONV(net_c * 2, out_c, pad=1, dilate=1)

    def CONV(self, in_c, out_c, pad=1, dilate=1):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=pad, dilation=dilate),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        hxin = self.conv_in(x)

        hx1 = self.enc1(hxin)
        hx2 = self.enc2(hx1)
        hx3 = self.enc3(hx2)

        hx4 = self.bridge(hx3)

        hx3d = self.dec3(torch.cat((hx4, hx3), dim=1))
        hx2d = self.dec2(torch.cat((hx3d, hx2), dim=1))
        hx1d = self.dec1(torch.cat((hx2d, hx1), dim=1))

        return hx1d + hxin         
                       
class U2_NET(nn.Module):
    def __init__(self,in_c,out_c):
        super().__init__()
        
        # Encoders
        self.down = nn.MaxPool2d(2,2,ceil_mode=True)
        self.EN1 = RSU(7,in_c,32,64) 
        self.EN2 = RSU(6,64,32,128) 
        self.EN3 = RSU(5,128,64,256)
        self.EN4 = RSU(4,256,128,512)
        self.EN5 = RSU4F(512,256,512)
        self.bottle_neck = RSU4F(512,256,512)
        
        # Decoders 
        self.DC5 = RSU4F(1024,256,512) 
        self.DC4 = RSU(4,1024,128,256)
        self.DC3 = RSU(5,512,64,128)
        self.DC2 = RSU(6,256,32,64)
        self.DC1 = RSU(7,128,16,64)
        
        # Side convolutions
        self.S1 = nn.Conv2d(64,out_c,3,padding=1) 
        self.S2 = nn.Conv2d(64,out_c,3,padding=1)
        self.S3 = nn.Conv2d(128,out_c,3,padding=1)
        self.S4 = nn.Conv2d(256,out_c,3,padding=1)
        self.S5 = nn.Conv2d(512,out_c,3,padding=1)
        self.S6 = nn.Conv2d(512,out_c,3,padding=1)
        
        # now at last after appending all the sides output we will fuse them by (1x1) conv and then apply sigmoid
        # final conv (1x1)
        self.final_conv = nn.Conv2d(6*out_c,out_c,1)
    
    
    def UP_SAMPLE(self,src,tar):
        return F.interpolate(src, size=tar.shape[2:], mode='bilinear', align_corners=False)
        
    def forward(self,x):
        
        # Encoding path
        out_E1 = self.EN1(x)
        out_p1 = self.down(out_E1)
        out_E2 = self.EN2(out_p1)
        out_p2 = self.down(out_E2)
        out_E3 = self.EN3(out_p2)
        out_p3 = self.down(out_E3)
        out_E4 = self.EN4(out_p3)
        out_p4 = self.down(out_E4)
        out_E5 = self.EN5(out_p4)
        out_p5 = self.down(out_E5)
        
        # bottle neck
        out_bot = self.bottle_neck(out_p5)
        
        # decoding path 
        out_U1 = self.UP_SAMPLE(out_bot,out_E5)
        out_D5 = self.DC5(torch.cat((out_U1,out_E5),dim=1))
        out_U2 = self.UP_SAMPLE(out_D5,out_E4)
        out_D4 = self.DC4(torch.cat((out_U2,out_E4),dim=1))
        out_U3 = self.UP_SAMPLE(out_D4,out_E3)
        out_D3 = self.DC3(torch.cat((out_U3,out_E3),dim=1))
        out_U4 = self.UP_SAMPLE(out_D3,out_E2)
        out_D2 = self.DC2(torch.cat((out_U4,out_E2),dim=1))
        out_U5 = self.UP_SAMPLE(out_D2,out_E1)
        out_D1 = self.DC1(torch.cat((out_U5,out_E1),dim=1))
        
        # Side outputs 
        out_S1 = self.S1(out_D1)
        out_S2 = self.S2(out_D2)
        out_S3 = self.S3(out_D3)
        out_S4 = self.S4(out_D4)
        out_S5 = self.S5(out_D5)
        out_S6 = self.S6(out_bot)
        
        # upsampling side outputs
        # upsampling means increasing (H,W) to input image (H,W) 
        out_US1 = self.UP_SAMPLE(out_S1,out_D1) 
        out_US2 = self.UP_SAMPLE(out_S2,out_D1) 
        out_US3 = self.UP_SAMPLE(out_S3,out_D1) 
        out_US4 = self.UP_SAMPLE(out_S4,out_D1) 
        out_US5 = self.UP_SAMPLE(out_S5,out_D1) 
        out_US6 = self.UP_SAMPLE(out_S6,out_D1) 
        
        # final conv (1x1)
        out_final = self.final_conv(torch.cat((out_US1,out_US2,out_US3,out_US4,out_US5,out_US6),dim=1))
        
        # Following alot of returns are for U2_NET paper custom loss function, when we do 
        # inference for prediction we only look at first sigmoid 
        # the first sigmoid return us the probaility for every pixel to be o or 1 i.e: backgroung or foreground
        return (
                    F.sigmoid(out_final),
                    F.sigmoid(out_US1),
                    F.sigmoid(out_US2),
                    F.sigmoid(out_US3),
                    F.sigmoid(out_US4),
                    F.sigmoid(out_US5),
                    F.sigmoid(out_US6)
                )
               
model = U2_NET(3,1)
print(model)