"""Exercise scheduler accounting against synthetic records without a cluster."""

import json
import subprocess
import unittest
from unittest.mock import patch

from rtn import accounting


def _slurm_line(**fields):
    return "|".join(str(fields.get(column.split("%", 1)[0], ""))
                    for column in accounting._SLURM_FIELDS)


class AccountingTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(accounting.subprocess, "run")
        self.addCleanup(patcher.stop)
        self.query = patcher.start()

    def pbs(self, jobs, number=42, **kwargs):
        self.query.return_value.stdout = json.dumps({"pbs_server": "example.invalid", "Jobs": jobs})
        return accounting.read_job("pbs", number, **kwargs)

    def slurm(self, *rows, number=42):
        self.query.return_value.stdout = "\n".join(_slurm_line(**row) for row in rows)
        return accounting.read_job("slurm", number)

    def test_pbs_finished_record(self):
        record = self.pbs({"42.example.invalid": {
            "job_state": "F", "Exit_status": 0, "exec_host": "example.invalid/0",
            "qtime": "Mon Dec 14 08:04:00 2026", "stime": "Mon Dec 14 08:05:00 2026",
            "obittime": "2026-12-14T09:05:15+01:00", "mtime": "Mon Dec 14 08:10:00 2026",
            "Resource_List": {"walltime": "01:00:00", "ncpus": 4, "ngpus": 0, "mem": "2gb"},
            "resources_used": {"walltime": "00:00:15", "cput": "00:00:30", "mem": "1048576kb"},
        }}, bin_dir="/scheduler/bin")
        self.assertEqual(self.query.call_args.args[0],
                         ["/scheduler/bin/qstat", "-xf", "-F", "json", "42"])
        self.assertEqual(self.query.call_args.kwargs["env"]["TZ"], "UTC")
        self.assertEqual(record, {
            "status": "completed", "end_reason": "normal-exit", "exit_code": 0,
            "reserved_s": 3600, "elapsed_s": 15, "queue_s": 60, "cpu_s": 30,
            "cpus": 4, "avg_cpus": 2.0, "cpu_pct": 50.0, "gpus": 0,
            "ram_mib": 2048, "peak_ram_mib": 1024, "ram_metric": "pbs-resources-used-mem",
            "started_utc": "2026-12-14T08:05:00Z", "finished_utc": "2026-12-14T08:05:15Z",
        })

    def test_pbs_array_records_do_not_mix_tasks_or_use_modification_time(self):
        jobs = {
            "42[].example.invalid": {"job_state": "B"},
            "42[3].example.invalid": {
                "job_state": "X", "Exit_status": -29, "mtime": "2026-12-14T02:11:20",
                "Resource_List": {"select": "2:ncpus=1:mem=4gb:ngpus=1+1:ncpus=2:mem=1gb:ngpus=0"},
            },
            "42[4].example.invalid": {"job_state": "X", "Exit_status": 3},
        }
        timeout = self.pbs(jobs, "42[3]")
        self.assertEqual(self.query.call_args.args[0], ["qstat", "-xf", "-F", "json", "-t", "42[3]"])
        self.assertEqual(timeout, {"status": "timeout", "end_reason": "walltime-limit", "exit_code": -29,
                                   "ram_mib": 9216, "cpus": 4, "gpus": 2})
        self.assertEqual(self.pbs(jobs, "42[4]"),
                         {"status": "failed", "end_reason": "nonzero-exit", "exit_code": 3})
        self.assertEqual(self.pbs(jobs, "42[]"), {"status": "running", "end_reason": "array-running"})
        self.assertEqual(self.pbs(jobs, "42[5]")["status"], "unknown")
        self.assertEqual(self.pbs(jobs)["status"], "unknown")

    def test_pbs_cancellation_timeout_and_missing_exit(self):
        for attributes, expected in (
            ({"comment": "Job deleted by example-user@example.invalid"}, ("cancelled", "cancelled")),
            ({"comment": "Job exceeded the walltime limit"}, ("timeout", "walltime-limit")),
            ({"Exit_status": -30}, ("failed", "out-of-memory")),
            ({"Exit_status": -31}, ("failed", "cpu-time-limit")),
            ({}, ("unknown", "exit-status-unavailable")),
        ):
            with self.subTest(expected=expected):
                record = self.pbs({"42.example.invalid": {"job_state": "F", **attributes}})
                self.assertEqual((record["status"], record["end_reason"]), expected)
                self.assertNotIn("example", str(record))

    def test_slurm_array_job_and_step_metrics(self):
        record = self.slurm(
            dict(JobID="42_3", State="TIMEOUT", TimelimitRaw=1500, ElapsedRaw=10, TotalCPU="00:19.500",
                 AllocCPUS=4, ReqCPUS=4, ReqTRES="cpu=4,mem=8G,node=1,gres/gpu=2,gres/gpu:example=2",
                 AllocTRES="cpu=4,mem=8G,node=1,gres/gpu=1,gres/gpu:example=1", ExitCode="0:0",
                 Submit="2026-12-14T06:00:00", Start="2026-12-14T07:00:00", End="2026-12-14T07:00:10"),
            dict(JobID="42_3.batch", MaxRSS="1048576K"), dict(JobID="42_3.0", MaxRSS="2G"),
            dict(JobID="42_4", State="FAILED", MaxRSS="32G"), dict(JobID="42_4.batch", MaxRSS="64G"),
            dict(JobID="420_3.batch", MaxRSS="128G"), number="42_3",
        )
        self.assertEqual(self.query.call_args.args[0][:5],
                         ["sacct", "--noheader", "--parsable2", "--jobs", "42_3"])
        self.assertEqual(record, {
            "status": "timeout", "end_reason": "walltime-limit", "exit_code": 0, "reserved_s": 90000,
            "elapsed_s": 10, "queue_s": 3600, "cpu_s": 19.5, "cpus": 4,
            "avg_cpus": 1.95, "cpu_pct": 48.75, "gpus": 1, "ram_mib": 8192,
            "peak_ram_mib": 2048, "ram_metric": "slurm-max-task-rss",
            "started_utc": "2026-12-14T07:00:00Z", "finished_utc": "2026-12-14T07:00:10Z",
        })

    def test_slurm_pending_ignores_placeholder_usage_and_forecast_dates(self):
        record = self.slurm(dict(JobID=42, State="PENDING", Start="2026-12-14T08:00:00",
                                 End="2026-12-14T09:00:00", ElapsedRaw=0, TotalCPU="00:00:00",
                                 ReqMem="2048Mc", ReqCPUS=3, ExitCode="0:0"))
        self.assertEqual(record, {"status": "queued", "end_reason": "pending", "cpus": 3, "ram_mib": 6144})

    def test_slurm_running_keeps_measured_elapsed_and_ignores_expected_end(self):
        record = self.slurm(dict(JobID=42, State="RUNNING", Start="2026-12-14T08:00:00",
                                 End="2026-12-14T09:00:00", ElapsedRaw=21, TotalCPU="00:00:00",
                                 ReqMem="8Gn", ReqNodes=2, AllocCPUS=4))
        self.assertEqual(record, {"status": "running", "end_reason": "running", "cpus": 4, "ram_mib": 16384,
                                  "elapsed_s": 21, "started_utc": "2026-12-14T08:00:00Z"})

    def test_slurm_cancellation_signal_and_day_durations(self):
        cancelled = self.slurm(dict(JobID=42, State="CANCELLED by 1234", ExitCode="0:0"))
        self.assertEqual(cancelled, {"status": "cancelled", "end_reason": "cancelled", "exit_code": 0})
        failed = self.slurm(dict(JobID=42, State="FAILED", ExitCode="0:9", TotalCPU="1-02:03:04.25"))
        self.assertEqual(failed, {"status": "failed", "end_reason": "signal", "cpu_s": 93784.25})

    def test_slurm_completed_without_accounting_keeps_utilization_unknown(self):
        record = self.slurm(dict(JobID=42, State="COMPLETED", ExitCode="0:0", ElapsedRaw=20,
                                 Start="2026-12-14T08:00:00", End="2026-12-14T08:00:20", TotalCPU="00:00:00",
                                 AllocCPUS=3, ReqTRES="cpu=3,mem=0M,node=1"))
        self.assertEqual(record, {"status": "completed", "end_reason": "normal-exit", "exit_code": 0,
                                  "cpus": 3, "elapsed_s": 20, "started_utc": "2026-12-14T08:00:00Z",
                                  "finished_utc": "2026-12-14T08:00:20Z"})

    def test_missing_ambiguous_malformed_or_unsafe_records(self):
        unavailable = {"status": "unknown", "end_reason": "accounting-unavailable"}
        self.assertEqual(self.pbs({"42.one.invalid": {}, "42.two.invalid": {}}), unavailable)
        self.assertEqual(self.slurm(dict(JobID="42.batch", State="COMPLETED")), unavailable)
        self.assertEqual(self.slurm(dict(JobID="42", State="COMPLETED"), dict(JobID="42", State="FAILED")),
                         unavailable)
        self.query.return_value.stdout = "not json"
        self.assertEqual(accounting.read_job("pbs", 42), unavailable)
        self.query.side_effect = subprocess.CalledProcessError(1, ["qstat"], stderr="private output")
        self.assertEqual(accounting.read_job("pbs", 42), unavailable)
        self.query.reset_mock()
        for scheduler, job_id in (("pbs", "42.example.invalid"), ("slurm", "--help"), ("local", 42)):
            with self.assertRaisesRegex(ValueError, "invalid job number"):
                accounting.read_job(scheduler, job_id)
        self.query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
