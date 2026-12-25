// The memories of nanoLPU for simulation. For a real chip or an FPGA, memory_1024x128 is
// replaced by the memory blocks that the chip offers. Everything else stays the same.
`default_nettype none

// 16 KB: 1024 words of 16 bytes. One access per clock. The answer comes one clock later.
module memory_1024x128 (
    input  wire         clk, en, we,
    input  wire [15:0]  mask,               // which bytes to write
    input  wire [9:0]   addr,
    input  wire [127:0] din,
    output reg  [127:0] dout
);
    reg [127:0] mem [0:1023];
    integer i;
    always @(posedge clk) if (en) begin
        if (we) begin for (i = 0; i < 16; i = i + 1) if (mask[i]) mem[addr][8*i +: 8] <= din[8*i +: 8]; end
        else dout <= mem[addr];
    end
endmodule

// 13 of these blocks hold the 13,290 words of the weight file.
module weight_memory #(parameter BLOCKS = 13) (
    input  wire         clk, en, we,
    input  wire [3:0]   lane,               // which quarter of the word to write
    input  wire [13:0]  addr,
    input  wire [31:0]  din,
    output wire [127:0] dout
);
    wire [127:0] q [0:BLOCKS-1];
    reg  [3:0]   sel;
    always @(posedge clk) if (en) sel <= addr[13:10];
    genvar b;
    generate for (b = 0; b < BLOCKS; b = b + 1) begin : block
        memory_1024x128 m (.clk(clk), .en(en && addr[13:10] == b), .we(we), .addr(addr[9:0]), .din({4{din}}),
                           .mask({{4{lane[3]}}, {4{lane[2]}}, {4{lane[1]}}, {4{lane[0]}}}), .dout(q[b]));
    end endgenerate
    assign dout = q[sel];
endmodule
`default_nettype wire
