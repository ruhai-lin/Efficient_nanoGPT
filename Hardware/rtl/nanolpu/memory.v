// The memory of nanoLPU: 14,336 words of 16 bytes, together 224 KB.
//   blocks 0 to 5   2,048 words each   weights
//   block 6         1,024 words        the rest of the weights
//   block 7         1,024 words        keys and values of earlier characters
`default_nettype none

module memory (
    input  wire         clk,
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
    wire [2:0]   block  = a_addr[13:11] == 6 ? {2'b11, a_addr[10]} : a_addr[13:11];
    wire [15:0]  a_mask = 16'h000F << {a_lane, 2'b00};
    wire [127:0] q [0:7];
    reg  [2:0]   answer;                    // the block that was asked last
    always @(posedge clk) if (a_en) answer <= block;

    genvar i;
    generate for (i = 0; i < 7; i = i + 1) begin : weights
        ram #(.A(i == 6 ? 10 : 11)) ram (.clk(clk), .en(a_en && block == i), .we(a_we), .mask(a_mask),
            .addr(a_addr[(i == 6 ? 9 : 10):0]), .din({4{a_din}}), .dout(q[i]));
    end endgenerate
    // The computer can read block 7 too, to test it. The chip itself uses it through the other port.
    ram #(.A(10)) kv (.clk(clk), .en(b_en || a_en && block == 7), .we(b_en ? b_we : a_we), .mask(b_en ? 16'd1 << b_byte : a_mask),
                      .addr(b_en ? b_addr : a_addr[9:0]), .din(b_en ? {16{b_din}} : {4{a_din}}), .dout(q[7]));
    assign a_dout = q[answer];
    assign b_dout = q[7];
endmodule
`default_nettype wire
