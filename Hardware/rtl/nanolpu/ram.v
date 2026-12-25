// One memory block for simulation: 2^A words of 16 bytes, one access per clock, the answer comes one
// clock later. On a real chip or an FPGA, a ready-made memory block takes the place of this file.
module ram #(parameter A = 11) (
    input  wire         clk, en, we,
    input  wire [15:0]  mask,               // which bytes to write
    input  wire [A-1:0] addr,
    input  wire [127:0] din,
    output reg  [127:0] dout
);
    reg [127:0] mem [0:(1<<A)-1];
    integer i;
    always @(posedge clk) if (en) begin
        if (we) begin for (i = 0; i < 16; i = i + 1) if (mask[i]) mem[addr][8*i +: 8] <= din[8*i +: 8]; end
        else dout <= mem[addr];
    end
endmodule
