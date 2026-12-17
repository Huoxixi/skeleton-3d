# SPDX-License-Identifier: GPL-3.0-only
"""Isolated owned-result I/O binding candidate, preserving the model graph."""
import time


def device_outputs_to_cpu(session, tensor, timings=None):
    """Bind each fresh CPU input; return independently owned CPU results.

    Bind/run/sync/copy timings are host intervals, not pure GPU kernel clocks.
    Binding is per call so no source input or device output survives here.
    The caller retains the existing provider-failure policy.
    """
    def step(name, fn):
        started=time.perf_counter_ns();result=fn()
        if timings is not None:timings[name]=timings.get(name,0.)+(time.perf_counter_ns()-started)/1e6
        return result
    binding=step('binding_create',session.io_binding)
    name=session.get_inputs()[0].name
    step('bind_input',lambda:binding.bind_cpu_input(name,tensor))
    def outputs():
        for output in session.get_outputs():binding.bind_output(output.name,'dml',0)
    step('bind_device_outputs',outputs)
    step('sync_inputs',binding.synchronize_inputs)
    step('run_bound',lambda:session.run_with_iobinding(binding))
    step('sync_outputs',binding.synchronize_outputs)
    return step('copy_outputs_to_cpu',binding.copy_outputs_to_cpu)
