// The memory of nanoLPU: 14,336 words of 16 bytes, together 224 KB, in 7 equal blocks of 2,048 words.
//   words      0 to 13,311   weights
//   words 13,312 to 14,335   keys and values of earlier characters: the second half of block 6
`default_nettype none

module memory (
    input  wire         clk, rst,
    // weights: written in quarters of a word, read as whole words
    input  wire         a_en, a_we,
    input  wire [1:0]   a_lane,
    input  wire [13:0]  a_addr,
    input  wire [31:0]  a_din,
    output wire [127:0] a_dout,
    // keys and values: written byte by byte, read as whole words
    input  wire         b_en, b_we,
    input  wire [3:0]   b_byte,
    input  wire [9:0]   b_addr,
    input  wire [7:0]   b_din,
    output wire [127:0] b_dout
);
    wire [2:0]   block  = a_addr[13:11];
    wire [15:0]  a_mask = 16'h000F << {a_lane, 2'b00};
    wire [127:0] q [0:7];
    reg  [2:0]   answer;                    // the block that was asked last
    always @(posedge clk) if (a_en) answer <= block;

    genvar i;
    generate for (i = 0; i < 6; i = i + 1) begin : weights
        ram ram (.clk(clk), .rst(rst), .en(a_en && block == i), .we(a_we), .mask(a_mask),
                 .addr(a_addr[10:0]), .din({4{a_din}}), .dout(q[i]));
    end endgenerate
    // Block 6 has two users. They never ask in the same clock cycle: its weights belong to the last
    // feed-forward step and to the scores of the characters, when no keys and values are needed.
    ram #(.PIECES(2)) shared (.clk(clk), .rst(rst), .en(b_en || a_en && block == 6), .we(b_en ? b_we : a_we),
                .mask(b_en ? 16'd1 << b_byte : a_mask), .addr(b_en ? {1'b1, b_addr} : a_addr[10:0]),
                .din(b_en ? {16{b_din}} : {4{a_din}}), .dout(q[6]));
    assign q[7]   = 128'd0;                 // there is no block 7
    assign a_dout = q[answer];
    assign b_dout = q[6];

    // synthesis translate_off
    always @(posedge clk) if (a_en && b_en && block == 6) begin $display("block 6 was asked twice at once"); $finish; end
    // synthesis translate_on
endmodule
`default_nettype wire
