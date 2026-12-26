import unittest
import numpy as np
from recommenda.data import demo_data, normalize
from recommenda.engine import Engine, PairwiseRanker, METHODS
from recommenda.evaluate import evaluate, ranking_metrics
from recommenda.split import temporal_split, targets


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        events, items = normalize(*demo_data(n_users=80, per_category=15))
        cls.train, cls.val, cls.test, _ = temporal_split(events)
        cls.engine = Engine(factors=8,candidate_k=20).fit(cls.train,items)
        cls.user = cls.engine.users[0]

    def test_all_algorithms_exclude_seen_and_no_duplicates(self):
        for method in METHODS:
            result = self.engine.recommend(self.user,k=10,method=method)
            ids = [r["item_id"] for r in result]
            self.assertEqual(len(ids),len(set(ids)))
            self.assertTrue(all(self.engine.item_index[i] not in self.engine.seen[self.user] for i in ids))
            self.assertEqual([r["rank"] for r in result],list(range(1,len(result)+1)))

    def test_cold_start_fallback(self):
        self.assertEqual(self.engine.recommend("guest",method="ranked"),self.engine.recommend("guest",method="popularity"))

    def test_feedback_updates_history_and_exclusions(self):
        item = self.engine.item_ids[0]
        hidden = self.engine.item_ids[1]
        hist, seen = self.engine.history("guest",[item],[hidden])
        self.assertEqual(len(hist),1)
        self.assertEqual(len(seen),2)
        result = self.engine.recommend("guest",liked=[item],hidden=[hidden])
        self.assertNotIn(item,[r["item_id"] for r in result])
        self.assertNotIn(hidden,[r["item_id"] for r in result])

    def test_pairwise_ranker_and_retrieval(self):
        ranker = PairwiseRanker().fit(self.engine,targets(self.train,self.val))
        self.assertGreater(ranker.pair_count,0)
        try:
            self.engine.ranker = ranker
            orders,batch,_ = self.engine.method_orders(self.user)
            self.assertTrue(set(orders["ranked"]).issubset(batch.indices))
            self.assertTrue(np.isfinite(ranker.score(batch.features)).all())
        finally:
            self.engine.ranker = None

    def test_metrics_known_example(self):
        r=ranking_metrics(["a","x","b"],{"a","b"},3)
        self.assertAlmostEqual(r["precision"],2/3)
        self.assertEqual(r["recall"],1)
        self.assertAlmostEqual(r["ndcg"],(1+1/2)/(1+1/np.log2(3)))
        self.assertAlmostEqual(r["map"],(1+2/3)/2)

    def test_candidate_recall_ceiling_and_determinism(self):
        target=targets(self.train,self.val)
        r=evaluate(self.engine,target,max_users=20)
        r2=evaluate(self.engine,target,max_users=20)
        self.assertEqual(r["models"],r2["models"])
        self.assertLessEqual(r["models"]["ranked"]["recall"],r["candidate_recall"]+1e-6)
