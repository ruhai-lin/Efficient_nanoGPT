// The memory blocks of nanoLPU on sky130, drawn by OpenRAM.
// This file takes the place of ../../rtl/nanolpu/ram.v.
`default_nettype none
module ram #(parameter A = 11) (
    input  wire         clk, en, we,
    input  wire [15:0]  mask,
    input  wire [A-1:0] addr,
    input  wire [127:0] din,
    output wire [127:0] dout
);
    // Each block has a spare row and a spare column that we do not use: address bit A and data bit 128.
    wire unused;
    generate if (A == 11) begin : kb32
        sram_1rw8_128x2048 sram (.clk0(clk), .csb0(!en), .web0(!we), .wmask0(mask), .spare_wen0(1'b0),
                                 .addr0({1'b0, addr}), .din0({1'b0, din}), .dout0({unused, dout}));
    end else begin : kb16
        sram_1rw8_128x1024 sram (.clk0(clk), .csb0(!en), .web0(!we), .wmask0(mask), .spare_wen0(1'b0),
                                 .addr0({1'b0, addr}), .din0({1'b0, din}), .dout0({unused, dout}));
    end endgenerate
endmodule
`default_nettype wire
