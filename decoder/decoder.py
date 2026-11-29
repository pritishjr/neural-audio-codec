
#this performs upsampling of the latent representation vector to the original audio input

from collections.abc import Sequence

import torch
import torch.nn as nn

from convolution.convblocks import CausalConv,CausalConvTranspose,CausalResBlock

class Decoder(nn.Module):
    #(B,D,T') -> (B,1,T)
    
    def __init__(
        self,
        out_channels: int=1,
        channels: int=32,
        latent_dim: int=128,
        strides: Sequence[int] = (8, 5, 4, 2), #reverse
        dilations: Sequence[int] = (9, 3, 1), #for the 3 layers of residual blocks
    ):
        super().__init__()
        
        bottleneck_channels = channels * (2 ** len(strides))
        curr_channels = bottleneck_channels
        
        #initial layer: project latent_dim -> bottleneck_channels (512)
        layers = [
            CausalConv(
                latent_dim,
                bottleneck_channels,
                kernel_size=7
            )
        ]
        
        for s in strides:
            
            k = 2*s
            out_ch = curr_channels // 2 #flooring for upsampling
            
            layers.append(nn.ELU())
            layers.append(
                CausalConvTranspose(
                    input_dim=curr_channels,
                    output_dim=out_ch,
                    kernel_size=k,
                    stride=s
                )
            )
            
            for d in dilations: #3 residual layers
                layers.append(
                    CausalResBlock(
                        in_dim=out_ch,
                        out_dim=out_ch,
                        dilation=d
                    )
                )
            
            curr_channels = out_ch #updated from bottleneck_channels
            
        layers.append(nn.ELU())
        layers.append(
            CausalConv(
                in_dim = curr_channels,
                out_dim= out_channels,
                kernel_size=7
            )
        )
        
        #model:
        self.model = nn.Sequential(*layers)
        
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        
        return self.model(x)
        
        
        
            
            
        
        