# Average power from simulated switching activity. Usage: VCD=file.vcd sta -exit power.tcl
read_liberty $::env(PDK_ROOT)/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib.gz
read_verilog runs/asic/final/nl/mac8.nl.v
link_design mac8
create_clock -name clk -period 20 [get_ports clk]
set_propagated_clock [get_clocks clk]
read_spef [glob runs/asic/final/spef/nom*/mac8*.spef]
read_vcd -scope tb/dut $::env(VCD)
report_power -digits 6
