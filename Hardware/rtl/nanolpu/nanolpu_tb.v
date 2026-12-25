// Loads the weights into nanoLPU through its pins, gives it one character, and prints what it writes.
// Options: +chars=300 +seed=1 +prompt=To_be,_or +weights=path/to/nanogpt_int8.hex   (_ stands for a space)
`timescale 1ns / 1ps
module nanolpu_tb;
    localparam WORDS = 13290;
    reg         clk = 0, rst = 1, load_en = 0, seed_en = 0, start = 0;
    reg  [15:0] load_addr = 0;
    reg  [31:0] load_data = 0;
    reg  [6:0]  token_in = 0;
    reg  [4:0]  pos_in = 0;
    wire        busy;
    wire [6:0]  token_out;
    nanolpu dut (.clk(clk), .rst(rst), .load_en(load_en), .load_addr(load_addr), .load_data(load_data), .seed_en(seed_en),
                 .start(start), .token_in(token_in), .pos_in(pos_in), .busy(busy), .token_out(token_out));
    always #10 clk = ~clk;                  // 50 MHz

    // the 65 characters the model knows, in the order of the weight file
    reg [8*65-1:0] abc = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    function [7:0] letter(input [6:0] t); letter = abc[8*(64 - t) +: 8]; endfunction
    function [6:0] number(input [7:0] c); integer j; begin number = 0; for (j = 0; j < 65; j = j + 1) if (letter(j[6:0]) == c) number = j[6:0]; end endfunction

    reg [127:0]   image [0:WORDS-1];
    reg [6:0]     text [0:99999];           // everything that has been read or written so far
    reg [8*200:1] path;
    reg [8*32:1]  prompt;
    integer chars, seed, w, i, a, len, pos, done, cycles, total, steps;

    // feed one character; the model answers with the next one
    task step(input [6:0] t, input integer p); begin
        @(negedge clk); start = 1; token_in = t; pos_in = p[4:0]; cycles = 0;
        @(negedge clk); start = 0;
        while (busy) begin @(negedge clk); cycles = cycles + 1; end
        total = total + cycles; steps = steps + 1;
    end endtask

    initial begin
        if (!$value$plusargs("chars=%d", chars)) chars = 300;
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        if (!$value$plusargs("weights=%s", path)) path = "../../weights/nanogpt_int8.hex";
        $readmemh(path, image);
        len = 0;
        if ($value$plusargs("prompt=%s", prompt)) begin
            for (i = 32; i > 0; i = i - 1) if (prompt[8*i -: 8] != 0) begin
                if (prompt[8*i -: 8] == "_") prompt[8*i -: 8] = " ";
                text[len] = number(prompt[8*i -: 8]); $write("%c", prompt[8*i -: 8]); len = len + 1;
            end
        end else begin text[0] = 0; len = 1; end
        repeat (4) @(negedge clk); rst = 0;
        for (w = 0; w < WORDS; w = w + 1) for (i = 0; i < 4; i = i + 1) begin
            @(negedge clk); a = 4 * w + i; load_en = 1; load_addr = a[15:0]; load_data = image[w][32*i +: 32];
        end
        @(negedge clk); load_en = 0; seed_en = 1; load_data = seed; @(negedge clk); seed_en = 0;

        total = 0; steps = 0; pos = 0;
        for (i = 0; i < len - 1; i = i + 1) begin step(text[i], pos); pos = pos + 1; end
        for (done = 0; done < chars; done = done + 1) begin
            if (pos == 32) begin            // the model sees 32 characters: keep the last 16 and go on
                pos = 0;
                for (i = len - 16; i < len - 1; i = i + 1) begin step(text[i], pos); pos = pos + 1; end
            end
            step(text[len - 1], pos); pos = pos + 1;
            text[len] = token_out; len = len + 1;
            $write("%c", letter(token_out)); $fflush;
        end
        $write("\n");
        $fdisplay(32'h8000_0002, "\n[%0d characters, %0d clock cycles each]", chars, total / steps);
        $finish(0);
    end
endmodule
