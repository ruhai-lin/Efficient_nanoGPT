// The memory of nanoLPU: 7 blocks of 32 KB, together 14,336 words of 16 bytes.
// Words 0 to 13,289 hold the weights. The last 1,024 words hold the keys and values of earlier characters.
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
    // The last block serves both sides. They never need it in the same clock: while keys and values
    // are used, no weights are read, and while they are written, the weights come from other blocks.
    wire [127:0] q [0:6];
    wire [15:0]  a_mask = 16'h000F << {a_lane, 2'b00};
    reg  [2:0]   block;
    always @(posedge clk) if (a_en) block <= a_addr[13:11];
    genvar i;
    generate for (i = 0; i < 7; i = i + 1) begin : bank
        wire a = a_en && a_addr[13:11] == i;
        wire b = i == 6 && b_en;
        ram_2048x128 ram (.clk(clk), .en(a | b), .we(b ? b_we : a_we), .mask(b ? 16'd1 << b_byte : a_mask),
                          .addr(b ? {1'b1, b_addr} : a_addr[10:0]), .din(b ? {16{b_din}} : {4{a_din}}), .dout(q[i]));
    end endgenerate
    assign a_dout = q[block];
    assign b_dout = q[6];
endmodule
`default_nettype wire
