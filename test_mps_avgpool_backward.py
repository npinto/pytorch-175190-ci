"""
Reproducer for https://github.com/pytorch/pytorch/issues/175190

MPS AvgPool2d/AdaptiveAvgPool2d backward crashes (SIGABRT) on channels_last.
Forward works fine — crash only on backward.
"""
import subprocess
import sys
import textwrap

import pytest
import torch
import torch.nn as nn

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)


def _run_in_subprocess(code):
    """Run code in a subprocess to isolate SIGABRT crashes."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        # Negative return code = killed by signal (e.g. -6 = SIGABRT)
        msg = f"exit code {result.returncode}"
        if result.returncode < 0:
            import signal

            try:
                sig = signal.Signals(-result.returncode).name
                msg = f"killed by {sig}"
            except ValueError:
                msg = f"killed by signal {-result.returncode}"
        if result.stderr:
            msg += f"\nstderr: {result.stderr[-500:]}"
        pytest.fail(msg)


@requires_mps
def test_avgpool2d_backward_channels_last():
    _run_in_subprocess("""\
        import torch
        import torch.nn as nn
        pool = nn.AvgPool2d(2)
        x = torch.randn(4, 3, 8, 8).to("mps")
        x = x.to(memory_format=torch.channels_last).requires_grad_(True)
        out = pool(x)
        out.sum().backward()
        torch.mps.synchronize()
        print("OK: AvgPool2d backward channels_last")
    """)


@requires_mps
def test_adaptive_avgpool2d_backward_channels_last():
    _run_in_subprocess("""\
        import torch
        import torch.nn as nn
        pool = nn.AdaptiveAvgPool2d((4, 4))
        x = torch.randn(4, 3, 8, 8).to("mps")
        x = x.to(memory_format=torch.channels_last).requires_grad_(True)
        out = pool(x)
        out.sum().backward()
        torch.mps.synchronize()
        print("OK: AdaptiveAvgPool2d backward channels_last")
    """)


@requires_mps
def test_maxpool2d_backward_channels_last():
    """MaxPool2d backward was fixed in nightly — included as reference."""
    _run_in_subprocess("""\
        import torch
        import torch.nn as nn
        pool = nn.MaxPool2d(2)
        x = torch.randn(4, 3, 8, 8).to("mps")
        x = x.to(memory_format=torch.channels_last).requires_grad_(True)
        out = pool(x)
        out.sum().backward()
        torch.mps.synchronize()
        print("OK: MaxPool2d backward channels_last")
    """)


@requires_mps
def test_avgpool2d_backward_contiguous():
    """Contiguous input should always work — sanity check."""
    _run_in_subprocess("""\
        import torch
        import torch.nn as nn
        pool = nn.AvgPool2d(2)
        x = torch.randn(4, 3, 8, 8, device="mps", requires_grad=True)
        out = pool(x)
        out.sum().backward()
        torch.mps.synchronize()
        grad_diff = (x.grad.cpu() - nn.AvgPool2d(2)(
            torch.randn(4, 3, 8, 8).requires_grad_(True)
        ).sum().backward() or x.grad.cpu()).abs().max().item()
        print("OK: AvgPool2d backward contiguous")
    """)


@requires_mps
def test_avgpool2d_grad_correctness_channels_last():
    """If it doesn't crash, check that gradients are actually correct."""
    _run_in_subprocess("""\
        import torch
        import torch.nn as nn

        pool = nn.AvgPool2d(2)
        base = torch.randn(4, 3, 8, 8)

        cpu_x = base.clone().to(memory_format=torch.channels_last).requires_grad_(True)
        mps_x = base.to("mps").clone().to(memory_format=torch.channels_last).requires_grad_(True)

        pool(cpu_x).sum().backward()
        pool.to("mps")(mps_x).sum().backward()
        torch.mps.synchronize()

        torch.testing.assert_close(mps_x.grad.cpu(), cpu_x.grad, atol=1e-4, rtol=1e-4)
        print("OK: AvgPool2d grad correctness channels_last")
    """)
