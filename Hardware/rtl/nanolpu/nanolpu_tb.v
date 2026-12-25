// A computer at the other end of the serial cable. It sends the weights to nanoLPU, types the
// beginning of a text, presses Enter, and shows what comes back.
// Options: +chars=300 +seed=1 +prompt=To_be,_or +weights=path/to/nanogpt_int8.hex   (_ stands for a space)
//          +test   read all the weights back and compare them
`timescale 1ns / 1ps
module nanolpu_tb;
    localparam WORDS = 13290, DIV = 4;      // a faster cable than in real life, to save simulation time
    reg  clk = 0, rst_n = 0, rx = 1;
    wire tx, busy;
    nanolpu_chip #(.DIV(DIV)) chip (.clk(clk), .rst_n(rst_n), .rx(rx), .tx(tx), .busy(busy));
    always #10 clk = ~clk;                  // 50 MHz

    task put(input [7:0] c); integer b; begin
        rx = 0; repeat (DIV) @(negedge clk);
        for (b = 0; b < 8; b = b + 1) begin rx = c[b]; repeat (DIV) @(negedge clk); end
        rx = 1; repeat (DIV) @(negedge clk);
    end endtask
    task get(output [7:0] c); integer b; begin
        while (tx) @(negedge clk);          // the start bit
        repeat (DIV + DIV / 2) @(negedge clk);
        for (b = 0; b < 8; b = b + 1) begin c[b] = tx; repeat (DIV) @(negedge clk); end
    end endtask
    task command(input [7:0] c, input [31:0] v); begin put(c); put(v[7:0]); put(v[15:8]); put(v[23:16]); put(v[31:24]); end endtask

    reg [127:0]   image [0:WORDS-1];
    reg [8*200:1] path;
    reg [8*32:1]  prompt;
    reg [7:0]     c;
    integer       chars, seed, i, j, errors;
    time          begun;

    initial begin
        if (!$value$plusargs("chars=%d", chars)) chars = 300;
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        if (!$value$plusargs("weights=%s", path)) path = "../../weights/nanogpt_int8.hex";
        $readmemh(path, image);
        repeat (8) @(negedge clk); rst_n = 1; repeat (8) @(negedge clk);

        command(8'h80, (4 * WORDS) << 16);
        for (i = 0; i < WORDS; i = i + 1) for (j = 0; j < 16; j = j + 1) put(image[i][8*j +: 8]);
        if ($test$plusargs("test")) begin
            errors = 0;
            command(8'h81, (4 * WORDS) << 16);
            for (i = 0; i < WORDS; i = i + 1) for (j = 0; j < 16; j = j + 1) begin
                get(c); if (c !== image[i][8*j +: 8]) errors = errors + 1;
            end
            $display("[memory test: %0d bytes read back, %0d errors]", 16 * WORDS, errors);
        end
        command(8'h82, seed);

        if ($value$plusargs("prompt=%s", prompt)) begin
            for (i = 32; i > 0; i = i - 1) if (prompt[8*i -: 8] != 0) begin
                c = prompt[8*i -: 8] == "_" ? " " : prompt[8*i -: 8]; put(c); $write("%c", c);
            end
        end else put("\n");
        put(8'h0D); begun = $time;
        for (i = 0; i < chars; i = i + 1) begin get(c); $write("%c", c); $fflush; end
        $write("\n");
        $fdisplay(32'h8000_0002, "\n[%0d characters in %0d ms on the chip]", chars, ($time - begun) / 1000000);
        $finish(0);
    end
endmodule
