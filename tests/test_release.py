import unittest
import tempfile
from pathlib import Path

import pandas as pd
from recommenda.data import load_data, normalize, demo_data, save_data
from recommenda.engine import Engine, METHODS
from recommenda.evaluate import evaluate
from recommenda.ranking import select_ranker, make_queries
from recommenda.retail import ingest_retail
from recommenda.split import temporal_split, targets
from recommenda.train import train, load_bundle


class ReleaseTests(unittest.TestCase):
    def test_retail_import_purchase_cancellation_metadata(self):
        rows = [
            ["100","12345A","Old title",2,"2010-12-01 08:26:00",2.5,12345,"UK"],
            ["101","12345A","New title",1,"2010-12-02 09:00:00",3,12346,"UK"],
            ["C102","12345A","New title",-1,"2010-12-02 09:05:00",3,12346,"UK"],
            ["103","POST","Postage",1,"2010-12-03 09:00:00",5,12346,"UK"],
            ["104","23456B","Other",1,"2010-12-04 10:00:00",2,None,"UK"],
        ]
        frame = pd.DataFrame(rows, columns=["InvoiceNo","StockCode","Description","Quantity","InvoiceDate","UnitPrice","CustomerID","Country"])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            frame.to_csv(p/"retail.csv",index=False)
            ingest_retail(p/"retail.csv",p/"prepared")
            events,items,source=load_data(p/"prepared")
            self.assertEqual(len(events),2)
            self.assertEqual(len(items),1)
            self.assertEqual(items.iloc[0].title,"Old title")
            self.assertEqual(source["currency"],"GBP")
            self.assertTrue(events.user_id.str.startswith("retail-").all())
            self.assertTrue((events.rating==5).all())
            self.assertEqual(events.iloc[0].timestamp,1291191960)

    def test_candidate_k_less_than_requested_k(self):
        events, items = normalize(*demo_data(n_users=50,per_category=12))
        eng=Engine(factors=8,candidate_k=3).fit(events,items)
        orders,batch,_=eng.method_orders("new-user",k=10)
        self.assertEqual(len(orders["ranked"]),10)
        self.assertTrue(set(orders["ranked"]).issubset(batch.indices.tolist()))

    def test_single_method_matches_offline_orders(self):
        events,items=normalize(*demo_data(n_users=60,per_category=12))
        engine=Engine(factors=8,candidate_k=20).fit(events,items)
        u=engine.users[0]
        orders,_,_=engine.method_orders(u,k=7)
        for method in METHODS:
            result=engine.recommend(u,k=7,method=method)
            self.assertEqual([r["item_id"] for r in result],[engine.item_ids[i] for i in orders[method]])

    def test_selection_uses_heldout_validation_queries(self):
        events,items=normalize(*demo_data(n_users=150,per_category=20))
        a,b,_,_=temporal_split(events)
        engine=Engine(factors=8,candidate_k=20).fit(a,items)
        ranker,meta=select_ranker(engine,targets(a,b),max_users=120)
        self.assertIn(meta["selected"],["pairwise","boosted","hybrid"])
        self.assertGreater(meta["selection_queries"],0)
        self.assertEqual(meta["fit_queries"]+meta["selection_queries"],meta["refit_queries"])
        self.assertIn("hybrid",meta["validation_ndcg"])

    def test_warm_validation_sampling_before_compute_cap(self):
        events,items=normalize(*demo_data(n_users=30,per_category=12))
        a,_,_,_=temporal_split(events)
        engine=Engine(factors=8,candidate_k=20).fit(a,items)
        warm=[u for u in engine.users if len(engine.history(u)[0])][:2]
        tgt={u:{engine.item_ids[next(i for i in range(len(engine.item_ids)) if i not in engine.seen[u])]} for u in warm}
        tgt.update({f"cold-{i}":{engine.item_ids[0]} for i in range(100)})
        self.assertEqual(len(make_queries(engine,tgt,max_users=2)),2)

    def test_observed_catalog_excludes_future_items(self):
        events,items=demo_data(n_users=50,per_category=12)
        future=events.timestamp.max()+100000
        events=pd.concat([events,pd.DataFrame([{"user_id":"new","item_id":"future","rating":5,"timestamp":future}])],ignore_index=True)
        items=pd.concat([items,pd.DataFrame([{"item_id":"future","title":"Only future","category":"Future","description":"future","price":10,"image_url":""}])],ignore_index=True)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);save_data(p/"d",events,items,{"kind":"synthetic_demo"})
            r=train(p/"d",p/"a",factors=8,candidate_k=20,max_eval_users=40)
            e=load_bundle(p/"a")["engine"]
            self.assertNotIn("future",e.item_index)
            self.assertGreaterEqual(r["out_of_catalog_positives_all_users"],1)
            self.assertLess(r["catalog_target_coverage"],1)
            pointer=(p/"a"/"latest.json").read_text()
            train(p/"d",p/"a",factors=8,candidate_k=20,max_eval_users=40)
            self.assertNotEqual(pointer,(p/"a"/"latest.json").read_text())
            self.assertEqual(len(list((p/"a").glob("*.joblib"))),2)
