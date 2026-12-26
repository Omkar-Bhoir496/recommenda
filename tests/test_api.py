import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from recommenda.api import create_app
from recommenda.data import demo_data, save_data
from recommenda.train import train, load_bundle


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)
        save_data(cls.root/"data", *demo_data(n_users=70,per_category=12), {"kind":"synthetic_demo"})
        cls.report=train(cls.root/"data",cls.root/"artifacts",factors=8,candidate_k=20,max_eval_users=40)
        cls.bundle=load_bundle(cls.root/"artifacts")
        cls.client=TestClient(create_app(bundle=cls.bundle, db_path=cls.root/"feedback.sqlite"))

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.temp.cleanup()

    def test_report_has_test_and_provenance(self):
        self.assertEqual(self.report["dataset"]["source"]["kind"],"synthetic_demo")
        self.assertEqual(self.report["split"]["train_events"]+self.report["split"]["validation_events"]+self.report["split"]["test_events"],self.report["dataset"]["events"])
        self.assertEqual(self.report["model_version"],self.bundle["report"]["model_version"])

    def test_health_catalog_and_validation(self):
        self.assertEqual(self.client.get("/api/health").json()["status"],"ready")
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertEqual(self.client.get("/static/app.js").status_code,200)
        self.assertEqual(self.client.get("/api/catalog?q=notaproduct").json()["total"],0)
        self.assertEqual(self.client.get("/api/recommendations/u?k=0").status_code,422)
        self.assertEqual(self.client.get("/api/recommendations/u?method=bad").status_code,422)
        self.assertEqual(self.client.post("/api/feedback",json={"user_id":"u","item_id":"fake","action":"like"}).status_code,404)

    def test_overview_profiles_have_history_summaries(self):
        profiles = self.client.get("/api/overview").json()["users"]
        self.assertTrue(profiles)
        for profile in profiles:
            history, _ = self.bundle["engine"].history(profile["id"])
            self.assertEqual(profile["positive_interactions"], len(history))
            self.assertGreaterEqual(profile["interactions"], profile["positive_interactions"])
            self.assertLessEqual(len(profile["interests"]), 2)
            self.assertTrue(set(profile["interests"]).issubset(set(self.bundle["engine"].categories[history])))

    def test_live_feedback_and_persistence(self):
        uid="fresh-shopper"
        first=self.client.get(f"/api/recommendations/{uid}").json()
        self.assertTrue(first["cold_start"])
        item=first["items"][0]["item_id"]
        payload={"user_id":uid,"item_id":item,"action":"like"}
        self.assertEqual(self.client.post("/api/feedback",json=payload).status_code,200)
        second=self.client.get(f"/api/recommendations/{uid}").json()
        self.assertFalse(second["cold_start"])
        self.assertNotIn(item,[r["item_id"] for r in second["items"]])
        with TestClient(create_app(bundle=self.bundle,db_path=self.root/"feedback.sqlite")) as reopened:
            self.assertEqual(reopened.get(f"/api/feedback/{uid}").json()["liked"],[item])
        payload["action"]="clear"
        self.client.post("/api/feedback",json=payload)
        self.assertTrue(self.client.get(f"/api/recommendations/{uid}").json()["cold_start"])

    def test_bounded_cache_feedback_key_and_telemetry(self):
        u="cache-guest"
        before=self.client.get("/api/monitoring").json()
        a=self.client.get("/api/recommendations/"+u).json()
        self.client.get("/api/recommendations/"+u)
        after=self.client.get("/api/monitoring").json()
        self.assertGreater(after["cache"]["hits"],before["cache"]["hits"])
        self.assertEqual(after["recommendation_requests"],before["recommendation_requests"]+2)
        iid=a["items"][0]["item_id"]
        self.client.post("/api/feedback",json={"user_id":u,"item_id":iid,"action":"hide"})
        r=self.client.get("/api/recommendations/"+u).json()
        self.assertNotIn(iid,[i["item_id"] for i in r["items"]])
        self.assertLessEqual(after["cache"]["current_size"],after["cache"]["max_size"])

    def test_missing_artifact(self):
        with TestClient(create_app(artifact_dir=self.root/"missing",db_path=self.root/"empty.sqlite")) as client:
            self.assertEqual(client.get("/api/health").json()["status"],"model_missing")
            self.assertEqual(client.get("/api/benchmark").status_code,503)
