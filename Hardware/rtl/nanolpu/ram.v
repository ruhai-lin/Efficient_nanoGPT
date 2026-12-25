// One memory block for simulation: 2,048 words of 16 bytes, one access per clock, the answer comes one
// clock later. On a real chip or an FPGA, a ready-made memory block takes the place of this file.
module ram #(parameter PIECES = 1) (          // on sky130, PIECES is the number of macros per block
    input  wire         clk, rst, en, we,
    input  wire [15:0]  mask,               // which bytes to write
    input  wire [10:0]  addr,
    input  wire [127:0] din,
    output reg  [127:0] dout
);
    reg [127:0] mem [0:2047];
    integer i;
    always @(posedge clk) if (en && !rst) begin
        if (we) begin for (i = 0; i < 16; i = i + 1) if (mask[i]) mem[addr][8*i +: 8] <= din[8*i +: 8]; end
        else dout <= mem[addr];
    end
endmodule
