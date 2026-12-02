"""Multi-core ProcessPool / ThreadPool batch runner for AntiFakeHiRes."""

from __future__ import annotations

import concurrent.futures
import threading
from dataclasses import asdict
from typing import Dict, List

from PySide6.QtCore import QObject, QRunnable, QThread, Signal

from ..analyzer.pipeline import analyze_file
from ..hardware import compute_execution_plan, detect_hardware_profile
from ..models import AnalysisReport, AppSettings


def _run_file_in_process(
    file_path: str,
    settings_dict: Dict,
    fft_workers: int,
    use_cuda: bool,
) -> AnalysisReport:
    """Picklable top-level worker executed in a child process (no PySide6 import)."""
    settings = AppSettings(**settings_dict)
    return analyze_file(
        file_path=file_path,
        settings=settings,
        fft_workers=fft_workers,
        use_cuda=use_cuda,
    )


class WorkerSignals(QObject):
    """Qt signals emitted by AnalysisTask."""

    started = Signal(str)
    progress = Signal(str, float)
    finished = Signal(str, object)
    failed = Signal(str, str)
    cancelled = Signal(str)


class AnalysisTask(QRunnable):
    """Single-file runnable executing off the UI thread."""

    def __init__(
        self,
        file_path: str,
        settings: AppSettings,
        cancel_event: threading.Event,
        fft_workers: int = 1,
        use_cuda: bool = False,
    ) -> None:
        super().__init__()
        self.file_path = file_path
        self.settings = settings
        self.cancel_event = cancel_event
        self.fft_workers = fft_workers
        self.use_cuda = use_cuda
        self.signals = WorkerSignals()

    def run(self) -> None:
        if self.cancel_event.is_set():
            self.signals.cancelled.emit(self.file_path)
            return

        self.signals.started.emit(self.file_path)
        try:
            report: AnalysisReport = analyze_file(
                file_path=self.file_path,
                settings=self.settings,
                progress_cb=lambda p: self.signals.progress.emit(self.file_path, p),
                cancel_check=self.cancel_event.is_set,
                fft_workers=self.fft_workers,
                use_cuda=self.use_cuda,
            )
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.file_path)
            else:
                self.signals.finished.emit(self.file_path, report)
        except InterruptedError:
            self.signals.cancelled.emit(self.file_path)
        except Exception as exc:
            self.signals.failed.emit(self.file_path, str(exc))


class BatchAnalysisCoordinator(QThread):
    """Hardware-aware multi-process / multi-thread batch execution coordinator."""

    started = Signal(str)
    progress = Signal(str, float)
    finished = Signal(str, object)
    failed = Signal(str, str)
    cancelled = Signal(str)
    batch_done = Signal()

    def __init__(
        self,
        targets: List[str],
        settings: AppSettings,
        cancel_event: threading.Event,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.targets = list(targets)
        self.settings = settings
        self.cancel_event = cancel_event

    def run(self) -> None:
        try:
            if not self.targets:
                return
            hw = detect_hardware_profile()
            use_mp, workers, fft_w, use_cuda = compute_execution_plan(
                len(self.targets), self.settings, hw
            )
            settings_dict = asdict(self.settings)

            if use_mp and len(self.targets) >= 2:
                try:
                    self._run_multiprocess(settings_dict, workers, fft_w, use_cuda)
                    return
                except Exception:
                    # Graceful fallback to ThreadPool if ProcessPool cannot spawn
                    if self.cancel_event.is_set():
                        return

            self._run_threaded(workers, fft_w, use_cuda)
        finally:
            self.batch_done.emit()

    def _run_multiprocess(
        self,
        settings_dict: Dict,
        workers: int,
        fft_w: int,
        use_cuda: bool,
    ) -> None:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_path: Dict[concurrent.futures.Future, str] = {}
            for fp in self.targets:
                if self.cancel_event.is_set():
                    self.cancelled.emit(fp)
                    continue
                self.started.emit(fp)
                fut = executor.submit(
                    _run_file_in_process, fp, settings_dict, fft_w, use_cuda
                )
                future_to_path[fut] = fp

            pending = set(future_to_path.keys())
            while pending:
                if self.cancel_event.is_set():
                    for fut in list(pending):
                        fut.cancel()
                        self.cancelled.emit(future_to_path[fut])
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

                done, pending = concurrent.futures.wait(
                    pending,
                    timeout=0.1,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for fut in done:
                    fp = future_to_path[fut]
                    if fut.cancelled():
                        self.cancelled.emit(fp)
                        continue
                    try:
                        report = fut.result()
                        self.finished.emit(fp, report)
                    except Exception as exc:
                        self.failed.emit(fp, str(exc))

    def _run_threaded(self, workers: int, fft_w: int, use_cuda: bool) -> None:
        def _run_one(fp: str) -> AnalysisReport:
            self.started.emit(fp)
            return analyze_file(
                file_path=fp,
                settings=self.settings,
                progress_cb=lambda p, f=fp: self.progress.emit(f, p),
                cancel_check=self.cancel_event.is_set,
                fft_workers=fft_w,
                use_cuda=use_cuda,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_path = {}
            for fp in self.targets:
                if self.cancel_event.is_set():
                    self.cancelled.emit(fp)
                    continue
                future_to_path[executor.submit(_run_one, fp)] = fp

            for fut in concurrent.futures.as_completed(future_to_path):
                fp = future_to_path[fut]
                try:
                    rep = fut.result()
                    if self.cancel_event.is_set():
                        self.cancelled.emit(fp)
                    else:
                        self.finished.emit(fp, rep)
                except InterruptedError:
                    self.cancelled.emit(fp)
                except Exception as exc:
                    self.failed.emit(fp, str(exc))
