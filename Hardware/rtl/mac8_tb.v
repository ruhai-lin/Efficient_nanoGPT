`timescale 1ns/1ps
// 10000 random MACs in dot products of length 64, self-checking.
module tb;
    reg clk = 0, clear = 1; reg signed [7:0] a = 0, b = 0; wire signed [23:0] acc;
    mac8 dut (.clk(clk), .clear(clear), .a(a), .b(b), .acc(acc));
    always #10 clk = ~clk;                       // 50 MHz
    integer i, seed = 1, errors = 0; reg signed [23:0] model = 0;
    reg signed [23:0] exp1 = 0, exp2 = 0;
    initial begin
`ifdef SDF
        $sdf_annotate(`SDF, `SDF_SCOPE);
`endif
        repeat (4) @(negedge clk);
        $dumpfile("mac8.vcd"); $dumpvars(0, dut);
        for (i = 0; i < 10000; i = i + 1) begin
            a = $random(seed); b = $random(seed); clear = (i % 64 == 0);
            model = clear ? a * b : model + a * b;
            exp2 = exp1; exp1 = model;
            @(negedge clk);
            if (i > 1 && acc !== exp2) errors = errors + 1;
        end
        $dumpoff; $display("MACs=10000 errors=%0d", errors); $finish;
    end
endmodule
