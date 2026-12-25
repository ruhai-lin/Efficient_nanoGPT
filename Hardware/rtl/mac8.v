// Signed 8-bit multiply-accumulate unit shared by the ASIC and FPGA flows.
// Ports are plain vectors: OpenSTA cannot read "signed" ports in a Yosys netlist.
module mac8 (
    input  wire        clk,
    input  wire        clear,   // start a new dot product
    input  wire [7:0]  a,       // two's complement
    input  wire [7:0]  b,       // two's complement
    output reg  [23:0] acc      // two's complement
);
    reg  [7:0]  a_q, b_q;
    reg         clear_q;
    wire [15:0] product;
    mul8s mul (.a(a_q), .b(b_q), .p(product));
    wire [23:0] product_ext = {{8{product[15]}}, product};
    always @(posedge clk) begin
        a_q     <= a;
        b_q     <= b;
        clear_q <= clear;
        acc     <= clear_q ? product_ext : acc + product_ext;
    end
endmodule

// The only target-specific part: the hard multiplier in the VTR architecture is
// unsigned, so the FPGA version corrects the result for negative operands.
module mul8s (input wire [7:0] a, input wire [7:0] b, output wire [15:0] p);
`ifdef UNSIGNED_MULTIPLIER
    wire [15:0] u = a * b;
    wire [7:0]  fix = (a[7] ? b : 8'd0) + (b[7] ? a : 8'd0);
    assign p = {u[15:8] - fix, u[7:0]};
`else
    wire signed [7:0] sa = a, sb = b;
    assign p = sa * sb;
`endif
endmodule
