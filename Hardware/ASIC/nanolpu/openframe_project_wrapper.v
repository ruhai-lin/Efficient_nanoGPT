// nanoLPU inside OpenFrame, the ready-made frame with 44 pads from https://github.com/chipfoundry/openframe_user_project
// (Apache License 2.0). The factory fixes the names and places of these ports. We only choose what each pad does.
//
// The choice fits the Caravel test board: pad 38 is its clock, a switch connects pads 5 and 6 to its USB
// port, and pad 43 has a light, which is on while the chip thinks. All other pads stay off.
`default_nettype none
module openframe_project_wrapper (
    input  wire        porb_h, porb_l, por_l, resetb_h, resetb_l,
    input  wire [31:0] mask_rev,
    input  wire [43:0] gpio_in, gpio_in_h,
    output wire [43:0] gpio_out, gpio_oeb, gpio_inp_dis,
    output wire [43:0] gpio_ib_mode_sel, gpio_vtrip_sel, gpio_slow_sel, gpio_holdover,
    output wire [43:0] gpio_analog_en, gpio_analog_sel, gpio_analog_pol,
    output wire [43:0] gpio_dm2, gpio_dm1, gpio_dm0,
    inout  wire [43:0] analog_io, analog_noesd_io,
    input  wire [43:0] gpio_loopback_one, gpio_loopback_zero    // a constant 1 and 0 next to each pad
);
    localparam CLK = 38, RX = 5, TX = 6, LIGHT = 43;
    wire tx, busy;
    nanolpu_chip chip (
        .clk(gpio_in[CLK]), .rst_n(porb_l && resetb_l), .rx(gpio_in[RX]), .tx(tx), .busy(busy));

    genvar i;
    generate for (i = 0; i < 44; i = i + 1) begin : pad
        localparam OUT = i == TX || i == LIGHT, IN = i == CLK, PULL = i == RX;      // PULL: input that rests at 1
        wire one = gpio_loopback_one[i], zero = gpio_loopback_zero[i];
        // drive mode: 110 output, 010 weak 1, 001 input, 000 off
        assign gpio_dm2[i] = OUT ? one : zero;
        assign gpio_dm1[i] = OUT || PULL ? one : zero;
        assign gpio_dm0[i] = IN ? one : zero;
        assign gpio_oeb[i] = OUT || PULL ? zero : one;
        assign gpio_inp_dis[i] = IN || PULL ? zero : one;
        assign gpio_out[i] = i == TX ? tx : i == LIGHT ? busy : PULL ? one : zero;
        assign gpio_ib_mode_sel[i] = zero;
        assign gpio_vtrip_sel[i] = zero;
        assign gpio_slow_sel[i] = zero;
        assign gpio_holdover[i] = zero;
        assign gpio_analog_en[i] = zero;
        assign gpio_analog_sel[i] = zero;
        assign gpio_analog_pol[i] = zero;
    end endgenerate
endmodule
`default_nettype wire
