// The calculating part of nanoLPU. A character goes in, the next character comes out.
//
// All weights sit in memory on the chip, in the order in which they are needed, so reading them
// is just counting: 0, 1, 2, ... There is one row of 16 MACs. Everything else serves this row.
//
//   weight memory --> word --\
//                             16 MACs --> acc --> scaler --> x, buf0, buf1, key/value memory
//   buf0 / buf1   --> act  --/
//
// ../../reference/nanogpt_int8.py does the same arithmetic in Python and must print the same text.
`default_nettype none

module nanolpu (
    input  wire        clk,
    input  wire        rst,
    // before the first character: write the weights, 32 bits at a time
    input  wire        load_en,
    input  wire [15:0] load_addr,           // {word, quarter of the word}
    input  wire [31:0] load_data,
    input  wire        seed_en,             // load_data is the seed of the random numbers
    input  wire        peek_en,             // read the memory at load_addr, to test the chip
    output wire [31:0] peek_data,           // valid two clocks later
    // for every character
    input  wire        start,
    input  wire [6:0]  token_in,            // the character, as a number from 0 to 64
    input  wire [4:0]  pos_in,              // its position in the text, 0 to 31
    output reg         busy,
    output reg  [6:0]  token_out            // the next character, valid when busy goes low
);
    // ---------------------------------------------------------------- the program
    // Every character runs through the same list of steps, four layers and then the final scores.
    localparam CONST = 4'd0, NORM1 = 4'd1, Q = 4'd2, K = 4'd3, V = 4'd4, ATTEND = 4'd5, PROJ = 4'd6,
               NORM2 = 4'd7, FC1 = 4'd8, FC2 = 4'd9, HEAD = 4'd10;
    // What the chip does right now to carry out a step.
    localparam IDLE = 4'd0, EMBED = 4'd1, NEXT = 4'd2, FETCH = 4'd3, SUM = 4'd4, SQUARE = 4'd5, ROOT = 4'd6,
               INVERT = 4'd7, SCALE = 4'd8, MATRIX = 4'd9, SCORE = 4'd10, SOFT = 4'd11, DIVIDE = 4'd12, MIX = 4'd13;
    // What a word on its way through the MACs is for. Matrices use the number of their step.
    localparam W_CONST = 4'd0, W_BIAS = 4'd1, W_SCORE = 4'd11, W_SOFT = 4'd12, W_MIX = 4'd13;

    localparam POS_BASE = 14'd260, LAYER_BASE = 14'd388;    // first words of the weight file, see there

    reg [3:0]  state, step;
    reg [2:0]  layer;                       // 0 to 3, and 4 for the final scores
    reg [1:0]  head;
    reg [7:0]  n;                           // counts inside a state
    reg [7:0]  row;
    reg [3:0]  col;
    reg        bias_turn, issuing;
    reg [2:0]  drain;                       // wait until the pipeline is empty
    reg [6:0]  token;
    reg [4:0]  pos;
    reg [13:0] wa;                          // the weight counter

    wire       has_bias = step >= PROJ;
    wire [3:0] last_col = step == FC2 ? 4'd15 : 4'd3;
    wire [7:0] last_row = step == FC1 ? 8'd255 : step == HEAD ? 8'd64 : 8'd63;

    // ---------------------------------------------------------------- memories
    wire         embed_rd = state == EMBED && n[3:0] == 0 && !n[7];
    wire [13:0]  embed_a  = n[6] ? POS_BASE + {7'd0, pos, n[5:4]} : {5'd0, token, n[5:4]};
    wire         scale_rd = state == SCALE && n[2:0] == 0 && !n[7];
    wire         count_rd = state == FETCH && issuing || state == MATRIX && issuing || scale_rd;

    // Keys and values of earlier characters. Keys: one word per position. Values are stored the other
    // way round, one word holds the same number of 16 positions, so that mixing them is a dot product too.
    wire         score_rd = (state == SCORE || state == SOFT) && issuing;
    wire         mix_rd   = state == MIX && issuing;
    wire         kv_we;
    wire [9:0]   kv_wa;
    wire [3:0]   kv_byte;
    wire [7:0]   kv_d;

    wire [127:0] weight_q, kv_q;
    memory mem (
        .clk(clk), .rst(rst),
        .a_en(load_en | peek_en | embed_rd | count_rd), .a_we(load_en), .a_lane(load_addr[1:0]), .a_din(load_data),
        .a_addr(load_en | peek_en ? load_addr[15:2] : embed_rd ? embed_a : wa), .a_dout(weight_q),
        .b_en(score_rd | mix_rd | kv_we), .b_we(kv_we), .b_byte(kv_byte), .b_din(kv_d),
        .b_addr(kv_we ? kv_wa : mix_rd ? {1'b1, layer[1:0], head, row[3:0], col[0]} : {1'b0, layer[1:0], head, n[4:0]}),
        .b_dout(kv_q));

    reg signed [15:0] x [0:63];             // the running state of the current character ("residual stream")
    reg [127:0] buf0 [0:15];                // 256 numbers of 8 bits
    reg [127:0] buf1 [0:3];                 //  64 numbers of 8 bits

    // ---------------------------------------------------------------- the pipeline
    // Stage 0: choose an address.  1: the memory answers.  2: multiply and add.  3: accumulate.
    // Stage 4: multiply by a scale factor.  5: round, clip, store.
    reg        v0;  reg [3:0] k0;  reg f0, l0, m0;  reg [3:0] a0;  reg [7:0] d0;      // valid, kind, first, last, mask, act, destination
    always @* begin
        v0 = 0; k0 = step; f0 = col == 0; l0 = 1; m0 = 0; a0 = col; d0 = row;
        case (state)
            FETCH:  begin v0 = issuing; k0 = W_CONST; d0 = n; end
            MATRIX: begin v0 = issuing; if (bias_turn) k0 = W_BIAS; l0 = col == last_col; end
            SCORE:  begin v0 = issuing; k0 = W_SCORE; f0 = 1; a0 = {2'b0, head}; d0 = n; end
            SOFT:   begin v0 = issuing; k0 = W_SOFT;  f0 = 1; a0 = {2'b0, head}; d0 = n; m0 = n > {3'b0, pos}; end
            MIX:    begin v0 = issuing; k0 = W_MIX;   l0 = col[0] == pos[4]; d0 = {2'b0, head, row[3:0]}; end
            default: ;
        endcase
    end

    reg       v1, f1, l1, m1, v2, f2, l2, m2, v3, f3, l3, m3, v4, m4, v5, m5;
    reg [3:0] k1, k2, k3, k4, k5, a1, a2;
    reg [7:0] d1, d2, d3, d4, d5;
    always @(posedge clk) begin
        v1 <= v0 && !rst; k1 <= k0; f1 <= f0; l1 <= l0; m1 <= m0; a1 <= a0; d1 <= d0;
        v2 <= v1 && !rst; k2 <= k1; f2 <= f1; l2 <= l1; m2 <= m1; a2 <= a1; d2 <= d1;
        v3 <= v2 && !rst && k2 > W_BIAS; k3 <= k2; f3 <= f2; l3 <= l2; m3 <= m2; d3 <= d2;
        v4 <= v3 && !rst && l3; k4 <= k3; m4 <= m3; d4 <= d3;
        v5 <= v4 && !rst; k5 <= k4; m5 <= m4; d5 <= d4;
    end

    // stage 1
    reg         read1, kv1;
    reg [127:0] word;                       // the word that is in use now
    always @(posedge clk) begin
        read1 <= embed_rd | count_rd | peek_en;  kv1 <= score_rd | mix_rd;
        if (read1) word <= weight_q; else if (kv1) word <= kv_q;
    end
    assign peek_data = word[32*load_addr[1:0] +: 32];

    // stage 2: the 16 MACs
    wire use_buf1 = k2 == PROJ || k2 == FC1 || k2 == W_SCORE || k2 == W_SOFT;
    wire [127:0] act = use_buf1 ? buf1[a2[1:0]] : buf0[a2];
    reg signed [19:0] dot_c, dot;
    integer i;
    always @* begin
        dot_c = 0;
        for (i = 0; i < 16; i = i + 1) dot_c = dot_c + $signed(word[8*i +: 8]) * $signed(act[8*i +: 8]);
    end
    always @(posedge clk) if (v2) dot <= dot_c;

    // the first words of a step are not weights but scale factors and biases
    reg [21:0]  mq, mk, mv, msoft, mproj, mfc1, mfc2;               // {s - 1, m}: multiply by m, shift right by s
    reg [23:0]  mattn;
    reg [127:0] bias;
    always @(posedge clk) if (v2) begin
        if (k2 == W_BIAS) bias <= word;
        if (k2 == W_CONST && !d2[0]) begin mq <= word[21:0]; mk <= word[53:32]; mv <= word[85:64]; msoft <= word[117:96]; end
        if (k2 == W_CONST &&  d2[0]) begin mattn <= word[23:0]; mproj <= word[53:32]; mfc1 <= word[85:64]; mfc2 <= word[117:96]; end
    end

    // stage 3: add up one row of the matrix
    reg signed [23:0] acc;
    wire signed [15:0] bias_r = bias[16*d3[2:0] +: 16];
    wire biased = k3 >= PROJ && k3 <= HEAD;
    always @(posedge clk) if (v3) acc <= (f3 ? (biased ? {{8{bias_r[15]}}, bias_r} : 24'd0) : acc) + {{4{dot[19]}}, dot};

    // ---------------------------------------------------------------- the scaler
    // One larger multiplier does all the odd jobs: scale factors, squares, LayerNorm, Softmax.
    reg  signed [23:0] best;
    reg  signed [15:0] mean;
    reg  signed [15:0] normed;
    reg         [15:0] inverse;
    wire        [5:0]  xi = state == EMBED ? n[5:0] - 6'd2 : state == SCALE ? n[6:1] : v5 ? d5[5:0] : n[5:0];
    wire signed [15:0] xr = x[xi];
    wire signed [16:0] centered = xr - mean;
    wire        [7:0]  n3 = n - 8'd3;                               // the second LayerNorm multiplication runs 3 cycles behind
    wire        [31:0] gain_offset = word[32*n3[2:1] +: 32];
    reg  signed [23:0] ma;  reg signed [16:0] mb;  reg [5:0] ms;  reg signed [15:0] mo;
    always @* begin
        ma = acc; mb = 0; ms = 0; mo = 0;
        case (state)
            SQUARE: begin ma = {{7{centered[16]}}, centered}; mb = centered; end
            SCALE:  if (!n[0]) begin ma = {{7{centered[16]}}, centered}; mb = {1'b0, inverse}; ms = 6'd15; end
                    else begin ma = {{8{normed[15]}}, normed}; mb = {gain_offset[15], gain_offset[15:0]}; ms = 6'd18; mo = gain_offset[31:16]; end
            default: case (k4)
                Q, HEAD: {ms, mb} = {mq[21:16],    1'b0, mq[15:0]};
                K:       {ms, mb} = {mk[21:16],    1'b0, mk[15:0]};
                V:       {ms, mb} = {mv[21:16],    1'b0, mv[15:0]};
                PROJ:    {ms, mb} = {mproj[21:16], 1'b0, mproj[15:0]};
                FC1:     {ms, mb} = {mfc1[21:16],  1'b0, mfc1[15:0]};
                FC2:     {ms, mb} = {mfc2[21:16],  1'b0, mfc2[15:0]};
                W_MIX:   {ms, mb} = {6'd22,        1'b0, inverse};
                W_SOFT:  begin ma = best - acc; {ms, mb} = {msoft[21:16], 1'b0, msoft[15:0]}; end
                default: ;
            endcase
        endcase
    end
    reg signed [40:0] prod;  reg [5:0] shift;  reg signed [15:0] offset;
    always @(posedge clk) begin prod <= ma * mb; shift <= ms - 6'd1; offset <= mo; end
    // round(prod / 2^s): shift by s - 1, add one half, drop the last bit
    wire signed [41:0] full    = {prod[40], prod} + {{16{offset[15]}}, offset, 10'd0};
    wire signed [41:0] shifted = full >>> shift;
    wire signed [41:0] result  = (shifted + 42'sd1) >>> 1;
    wire signed [7:0]  r127 = result > 127 ? 8'sd127 : result < -127 ? -8'sd127 : result[7:0];
    wire signed [7:0]  relu = result > 127 ? 8'sd127 : result < 0 ? 8'sd0 : result[7:0];
    wire signed [41:0] added = {{26{xr[15]}}, xr} + result;
    wire signed [15:0] added16 = added > 32767 ? 16'sd32767 : added < -32768 ? -16'sd32768 : added[15:0];

    // ---------------------------------------------------------------- Softmax and sampling
    wire [6:0] exp_y;
    wire signed [8:0] luck_y;
    exp_table  exp_t  (.i(result > 255 ? 8'd255 : result[7:0]), .y(exp_y));
    reg  [31:0] rng;
    wire [31:0] r1 = rng ^ (rng << 13), r2 = r1 ^ (r1 >> 17), r3 = r2 ^ (r2 << 5);
    luck_table luck_t (.i(r3[31:24]), .y(luck_y));
    wire [7:0] weight = m5 ? 8'd0 : {1'b0, exp_y};
    reg  [11:0] weight_sum;
    wire signed [23:0] lucky = result[23:0] + {{15{luck_y[8]}}, luck_y};
    always @(posedge clk) begin
        if (seed_en) rng <= load_data;
        if (v4 && k4 == W_SCORE && (d4 == 0 || acc > best)) best <= acc;
        if (v5 && k5 == W_SOFT) weight_sum <= (d5 == 0 ? 12'd0 : weight_sum) + {4'd0, weight};
        if (v5 && k5 == HEAD) begin
            rng <= r3;                                              // add luck to every score, keep the best
            if (d5 == 0 || lucky > best) begin best <= lucky; token_out <= d5[6:0]; end
        end
    end

    // ---------------------------------------------------------------- stage 5: store the result
    wire scale_we = state == SCALE && !n[0] && n >= 8'd4;
    wire [7:0] scale_i = (n - 8'd4) >> 1;
    wire       we0 = scale_we && step == NORM1 || v5 && (k5 == FC1 || k5 == W_SOFT);
    wire       we1 = scale_we && step == NORM2 || v5 && (k5 == Q || k5 == W_MIX);
    wire [7:0] wi  = state == SCALE ? scale_i : d5;
    wire [7:0] wd  = k5 == FC1 && v5 ? relu : k5 == W_SOFT && v5 ? weight : r127;
    wire [7:0] embed_byte = word[8*xi[3:0] +: 8];
    wire       embed_we = state == EMBED && n >= 8'd2;
    wire       x_we = embed_we || v5 && (k5 == PROJ || k5 == FC2);
    wire       embed_first = n < 8'd66;                             // characters first, then add the positions
    always @(posedge clk) begin
        if (we0) buf0[wi[7:4]][8*wi[3:0] +: 8] <= wd;
        if (we1) buf1[wi[5:4]][8*wi[3:0] +: 8] <= wd;
        if (x_we) x[xi] <= embed_we ? (embed_first ? 16'd0 : xr) + {{3{embed_byte[7]}}, embed_byte, 5'd0} : added16;
    end
    assign kv_we   = v5 && (k5 == K || k5 == V);
    assign kv_wa   = k5 == K ? {1'b0, layer[1:0], d5[5:4], pos} : {1'b1, layer[1:0], d5[5:4], d5[3:0], pos[4]};
    assign kv_byte = k5 == K ? d5[3:0] : pos[3:0];
    assign kv_d    = r127;

    // ---------------------------------------------------------------- square root and division, one bit per clock
    reg signed [21:0] sum;
    reg [39:0] number;                      // the sum of the squares, or the number to divide
    reg [20:0] rest;
    reg [28:0] answer;
    reg [19:0] divisor;
    wire [22:0] rest_in = state == ROOT ? {rest, number[39:38]} : {1'b0, rest, number[39]};
    wire [22:0] trial   = state == ROOT ? {answer[20:0], 2'b01} : {3'b0, divisor};
    wire        fits    = rest_in >= trial;
    wire [22:0] rest_out = fits ? rest_in - trial : rest_in;
    wire [28:0] answer_out = {answer[27:0], fits};
    wire signed [21:0] mean_c = (sum + 22'sd32) >>> 6;

    // ---------------------------------------------------------------- control
    wire phase_done = !issuing && drain == 0;
    always @(posedge clk) begin
        if (rst) begin
            state <= IDLE; busy <= 0; issuing <= 0;
        end else begin
            n <= n + 8'd1;
            if (count_rd) wa <= wa + 14'd1;
            if (!issuing && drain != 0) drain <= drain - 3'd1;
            case (state)
                IDLE: if (start) begin
                    busy <= 1; token <= token_in; pos <= pos_in; n <= 0; state <= EMBED;
                end
                EMBED: if (n == 8'd129) begin
                    wa <= LAYER_BASE; layer <= 0; step <= CONST; state <= NEXT;
                end
                NEXT: begin
                    n <= 0; row <= 0; col <= 0; head <= 0; sum <= 0; issuing <= 1; bias_turn <= has_bias; drain <= 3'd5;
                    state <= step == CONST ? FETCH : step == NORM1 || step == NORM2 ? SUM : step == ATTEND ? SCORE : MATRIX;
                end
                FETCH: begin
                    if (n[0] || layer[2]) issuing <= 0;             // two words, or one before the final scores
                    if (phase_done) begin step <= NORM1; state <= NEXT; end
                end
                // LayerNorm: mean, sum of squares, square root, one division, then scale all 64 numbers
                SUM: begin
                    sum <= sum + {{6{xr[15]}}, xr};
                    if (n == 8'd63) begin n <= 8'd255; state <= SQUARE; end
                end
                SQUARE: begin
                    if (n == 8'd255) begin mean <= mean_c[15:0]; number <= 0; end
                    if (n >= 8'd1 && n <= 8'd64) number <= number + {6'd0, prod[33:0]};
                    if (n == 8'd65) begin n <= 0; rest <= 0; answer <= 0; state <= ROOT; end
                end
                ROOT: begin
                    number <= {number[37:0], 2'b0}; rest <= rest_out[20:0]; answer <= answer_out;
                    if (n == 8'd19) begin
                        n <= 0; divisor <= answer_out[19:0] == 0 ? 20'd1 : answer_out[19:0];
                        number <= {1'b1, 39'd0}; rest <= 0; answer <= 0; state <= INVERT;
                    end
                end
                INVERT, DIVIDE: begin
                    number <= {number[38:0], 1'b0}; rest <= rest_out[20:0]; answer <= answer_out;
                    if (n == 8'd28) begin
                        inverse <= |answer_out[28:16] ? 16'hFFFF : answer_out[15:0];
                        n <= 0; issuing <= 1; drain <= 3'd5; state <= state == INVERT ? SCALE : MIX;
                    end
                end
                SCALE: begin
                    if (!n[7] || n == 8'd128) normed <= n[0] ? result[15:0] : normed;
                    if (n == 8'd130) begin step <= step == NORM2 ? FC1 : layer[2] ? HEAD : Q; state <= NEXT; end
                end
                MATRIX: begin
                    if (issuing) begin
                        if (bias_turn) bias_turn <= 0;
                        else if (col != last_col) col <= col + 4'd1;
                        else begin
                            col <= 0; row <= row + 8'd1; bias_turn <= has_bias && row[2:0] == 3'd7;
                            if (row == last_row) issuing <= 0;
                        end
                    end
                    if (phase_done) begin
                        if (step == HEAD) begin busy <= 0; state <= IDLE; end
                        else begin
                            if (step == FC2) layer <= layer + 3'd1;
                            step <= step == FC2 ? CONST : step + 4'd1; state <= NEXT;
                        end
                    end
                end
                // Attention, head by head: find the best score, turn scores into weights, mix the values
                SCORE: begin
                    if (n[4:0] == pos) issuing <= 0;
                    if (phase_done) begin n <= 0; issuing <= 1; drain <= 3'd5; state <= SOFT; end
                end
                SOFT: begin
                    if (n[4:0] == {pos[4], 4'd15}) issuing <= 0;
                    if (phase_done) begin
                        n <= 0; divisor <= {8'd0, weight_sum}; number <= {5'd0, mattn, 11'd0}; rest <= 0; answer <= 0;
                        row <= 0; col <= 0; state <= DIVIDE;
                    end
                end
                MIX: begin
                    if (issuing) begin
                        if (col[0] != pos[4]) col <= col + 4'd1;
                        else begin col <= 0; row <= row + 8'd1; if (row == 8'd15) issuing <= 0; end
                    end
                    if (phase_done) begin
                        head <= head + 2'd1; n <= 0; row <= 0; col <= 0; issuing <= 1; drain <= 3'd5; state <= SCORE;
                        if (head == 2'd3) begin step <= PROJ; state <= NEXT; end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
