// nanoLPU: a chip that writes. Connect it to a computer with a serial cable, send the weights,
// type the beginning of a text and press Enter. The chip continues the text until you press a key.
//
// The chip understands these bytes:
//   0x80, address (2 bytes), count (2 bytes), data   store data, 4 bytes at a time
//   0x81, address (2 bytes), count (2 bytes)         send stored data back, to test the memory
//   0x82, seed (4 bytes)                             start value of the random numbers
//   a letter or another character of the model       add it to the text
//   0x0D (Enter)                                     write, until any other byte arrives
//   0x1B (Esc)                                       forget the text
// Numbers with several bytes start with the lowest byte.
`default_nettype none

module nanolpu_chip #(
    parameter DIV = 10                      // clock cycles per bit on the cable: 1 million bits per second at 10 MHz
) (
    input  wire clk,
    input  wire rst_n,                      // low: start again
    input  wire rx,                         // from the computer
    output wire tx,                         // to the computer
    output wire busy                        // high while the chip calculates
);
    reg [2:0] rst_s, rx_s;                  // signals from outside pass three flip-flops before we trust them
    always @(posedge clk) begin rst_s <= {rst_s[1:0], !rst_n}; rx_s <= {rx_s[1:0], rx}; end
    wire rst = rst_s[2];

    // ---------------------------------------------------------------- the cable: start bit, 8 data bits, stop bit
    localparam [15:0] BIT = DIV - 1, HALF = DIV / 2 - 1;
    reg [15:0] rx_t, tx_t;
    reg [3:0]  rx_n, tx_n;
    reg [7:0]  rx_d;
    reg [9:0]  tx_d;
    reg        rx_v;                        // a byte has arrived
    reg        send;
    reg [7:0]  send_d;
    always @(posedge clk) begin
        rx_v <= 0;
        if (rst) rx_n <= 0;
        else if (rx_n == 0) begin rx_t <= HALF; if (!rx_s[2]) rx_n <= 1; end
        else if (rx_t != 0) rx_t <= rx_t - 16'd1;
        else begin                          // the middle of a bit
            rx_t <= BIT; rx_n <= rx_n + 4'd1;
            if (rx_n == 1 && rx_s[2]) rx_n <= 0;
            else if (rx_n == 10) begin rx_n <= 0; rx_v <= rx_s[2]; end
            else if (rx_n != 1) rx_d <= {rx_s[2], rx_d[7:1]};
        end
        if (rst) tx_n <= 0;
        else if (send) begin tx_d <= {1'b1, send_d, 1'b0}; tx_n <= 10; tx_t <= BIT; end
        else if (tx_n != 0) begin
            if (tx_t != 0) tx_t <= tx_t - 16'd1;
            else begin tx_t <= BIT; tx_n <= tx_n - 4'd1; tx_d <= {1'b1, tx_d[9:1]}; end
        end
    end
    assign tx = tx_n == 0 || tx_d[0];
    wire tx_free = tx_n == 0 && !send;

    // ---------------------------------------------------------------- the 65 characters that the model knows
    function [6:0] to_token(input [7:0] c);
        if (c >= "a" && c <= "z") to_token = c[6:0] - 7'd58;
        else if (c >= "A" && c <= "Z") to_token = c[6:0] - 7'd52;
        else case (c)
            "\n": to_token = 0;  " ": to_token = 1;  "!": to_token = 2;  "$": to_token = 3;  "&": to_token = 4;
            "'":  to_token = 5;  ",": to_token = 6;  "-": to_token = 7;  ".": to_token = 8;  "3": to_token = 9;
            ":":  to_token = 10; ";": to_token = 11; "?": to_token = 12; default: to_token = 127;
        endcase
    endfunction
    function [7:0] to_char(input [6:0] t);
        if (t >= 39) to_char = {1'b0, t + 7'd58};
        else if (t >= 13) to_char = {1'b0, t + 7'd52};
        else case (t[3:0])
            0: to_char = "\n"; 1: to_char = " "; 2: to_char = "!"; 3: to_char = "$";  4: to_char = "&";  5: to_char = "'";
            6: to_char = ",";  7: to_char = "-"; 8: to_char = "."; 9: to_char = "3"; 10: to_char = ":"; 11: to_char = ";";
            default: to_char = "?";
        endcase
    endfunction

    // ---------------------------------------------------------------- control
    localparam WAIT = 3'd0, HEADER = 3'd1, STORE = 3'd2, PEEK = 3'd3, REPLY = 3'd4,     // wait for a byte, move data
               READ = 3'd5, THINK = 3'd6, WRITE = 3'd7;                                 // continue the text
    reg [2:0]  state;
    reg [1:0]  cmd, n;
    reg [31:0] data;
    reg [15:0] addr, count;
    reg        load_en, seed_en, peek_en, start;
    reg [6:0]  text [0:31];                 // the last 32 characters
    reg [4:0]  len;                         // where the next character goes
    reg [5:0]  have;                        // how many characters there are, at most 32
    reg [5:0]  left;                        // how many of them the model still has to read
    reg [4:0]  pos;
    reg [2:0]  wait_n;
    reg        stop;                        // a key was pressed while the chip was writing
    wire       core_busy;
    wire [6:0] token_out;
    wire [31:0] peek_data;
    wire [6:0] typed = to_token(rx_d);
    wire       add = state == WAIT && rx_v && typed != 127 || state == WRITE && tx_free;
    wire [4:0] read_i = len - left[4:0];
    reg  [6:0] token;
    nanolpu core (.clk(clk), .rst(rst), .load_en(load_en), .load_addr(addr), .load_data(data), .seed_en(seed_en),
                  .peek_en(peek_en), .peek_data(peek_data),
                  .start(start), .token_in(token), .pos_in(pos), .busy(core_busy), .token_out(token_out));
    assign busy = core_busy;

    always @(posedge clk) begin
        load_en <= 0; seed_en <= 0; peek_en <= 0; start <= 0; send <= 0;
        if (load_en) begin addr <= addr + 16'd1; count <= count - 16'd1; end
        if (add) begin
            text[len] <= state == WAIT ? typed : token_out; len <= len + 5'd1;
            if (!have[5]) have <= have + 6'd1;
        end
        if (rst) begin state <= WAIT; have <= 0; len <= 0; end
        else case (state)
            WAIT: if (rx_v) begin
                n <= 0; cmd <= rx_d[1:0];
                if (rx_d[7]) state <= HEADER;
                if (rx_d == 8'h1B) have <= 0;
                if (rx_d == 8'h0D && have != 0) begin left <= have; pos <= 0; state <= READ; end
            end
            HEADER: if (rx_v) begin
                data <= {rx_d, data[31:8]}; n <= n + 2'd1;
                if (n == 3) begin
                    addr <= data[23:8]; count <= {rx_d, data[31:24]};
                    seed_en <= cmd == 2; state <= cmd == 0 ? STORE : cmd == 1 ? PEEK : WAIT;
                end
            end
            STORE: if (count == 0) state <= WAIT;
            else if (rx_v) begin data <= {rx_d, data[31:8]}; n <= n + 2'd1; load_en <= n == 3; end
            PEEK: begin                     // two clocks for the memory
                peek_en <= wait_n == 0; wait_n <= wait_n + 3'd1;
                if (wait_n == 4) begin data <= peek_data; wait_n <= 0; state <= REPLY; end
                if (count == 0) begin wait_n <= 0; peek_en <= 0; state <= WAIT; end
            end
            REPLY: if (tx_free) begin
                send <= 1; send_d <= data[7:0]; data <= data >> 8; n <= n + 2'd1;
                if (n == 3) begin addr <= addr + 16'd1; count <= count - 16'd1; state <= PEEK; end
            end
            READ: begin token <= text[read_i]; start <= 1; state <= THINK; end
            THINK: if (!start && !core_busy) begin
                pos <= pos + 5'd1; left <= left - 6'd1; state <= left == 1 ? WRITE : READ;
            end
            WRITE: if (tx_free) begin       // the answer to the last character is the next one
                send <= 1; send_d <= to_char(token_out); state <= READ;
                left <= pos == 0 ? 6'd16 : 6'd1;                    // all 32 places used: read the last 16 again
            end
        endcase
        if (rst) wait_n <= 0;
        if (state == WAIT) stop <= 0;
        else if (state >= READ && rx_v) stop <= 1;
        if (state == WRITE && tx_free && stop) state <= WAIT;
    end
endmodule
`default_nettype wire
