import csv
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from matrix import cases, positive_list
from test_benchmark import Handler

BASE=[sys.executable,"matrix.py","--model","mock","--revision","test-revision",
      "--precision","bf16","--gpu","CPU mock (not MI300X)","--rocm","not applicable",
      "--engine","synthetic SSE test","--concurrency","1,2","--output-tokens","8",
      "--repetitions","2","--requests","2","--warmup","0"]

class MatrixTests(unittest.TestCase):
    def test_cartesian_product(self):
        plan=cases([1,2],[8,16],3)
        self.assertEqual(len(plan),12)
        self.assertEqual(len({(p["concurrency"],p["max_tokens"],p["repeat"]) for p in plan}),12)
        self.assertEqual(positive_list("1,2,2"),[1,2])
    def test_dry_run_does_not_create_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"dry"
            proc=subprocess.run(BASE+["--run-dir",str(out),"--dry-run"],
                                check=True,capture_output=True,text=True)
            self.assertEqual(len(json.loads(proc.stdout)["cases"]),4)
            self.assertFalse(out.exists())
    def test_mock_matrix_exports_csv_and_refuses_overwrite(self):
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp)/"run"
                args=BASE+["--run-dir",str(out),"--base-url",f"http://127.0.0.1:{server.server_port}/v1"]
                subprocess.run(args,check=True,capture_output=True,timeout=20)
                with (out/"summary.csv").open() as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),4)
                self.assertTrue(all(r["successful"]=="2" for r in rows))
                self.assertTrue(all(r["exit_code"]=="0" for r in rows))
                self.assertEqual(len(list(out.glob("c*-t*-r*.json"))),4)
                self.assertNotEqual(subprocess.run(args,capture_output=True).returncode,0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

if __name__=="__main__":
    unittest.main()
