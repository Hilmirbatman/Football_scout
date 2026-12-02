"""Behavioural checks for chronology, similarity, retrieval and budget matching."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import numpy as np
import pandas as pd
from panna.scouting import HybridLSH,similarities
from panna.cluster_search import ClusterSearch,kmeans,davies_bouldin
from sklearn.metrics import davies_bouldin_score
from panna.valuation_history import lookup,followup
from analysis.scouting_pipeline import matched_selection


class ScoutingTests(unittest.TestCase):
    def test_future_stale_and_unlinked_values(self):
        h=pd.DataFrame({'tm_id':['1','1','2','3'],
                        'date':pd.to_datetime(['2020-06-01','2020-07-02','2018-01-01','2020-07-01']),
                        'market_value_in_eur':[10,999,20,0]})
        q=pd.DataFrame({'tm_id':['1','2','3',None],'cutoff':pd.Timestamp('2020-07-01')},index=[8,2,7,3])
        r=lookup(q,h)
        self.assertEqual(list(r.index),[8,2,7,3])
        self.assertEqual(r.loc[8,'observed_value'],10)
        self.assertTrue(pd.isna(r.loc[2,'observed_value']))
        self.assertEqual(r.loc[7,'observed_value'],0)
        self.assertTrue(pd.isna(r.loc[3,'observed_value']))
        p=pd.DataFrame({'player_id':['a','b'],'season_start':[2018,2018]},index=[8,2])
        links=pd.DataFrame({'player_id':['a'],'tm_id':[1]})
        f=followup(p,links,h)
        self.assertEqual(f.loc[8,'observed_value'],10)
        self.assertTrue(pd.isna(f.loc[2,'observed_value']))

    def test_weighted_jaccard_matches_explicit_sets(self):
        c=np.array([[2,1,0]],dtype=np.uint8);d=np.array([[1,2,1]],dtype=np.uint8)
        a={(i,j) for i,n in enumerate(c[0]) for j in range(n)}
        b={(i,j) for i,n in enumerate(d[0]) for j in range(n)}
        _,j,_=similarities(np.array([[1.,0.]]),c,np.array([[0.,1.]]),d)
        self.assertAlmostEqual(j[0,0],len(a&b)/len(a|b))

    def test_lsh_new_query_and_filter(self):
        rng=np.random.default_rng(4)
        u=rng.normal(size=(30,6));u=(u/np.linalg.norm(u,axis=1,keepdims=True)).astype(np.float32)
        c=rng.integers(0,20,size=(30,8),dtype=np.uint8)
        index=HybridLSH(u,c)
        ids,s,n=index.query(u[7].copy(),c[7].copy(),k=3)
        self.assertEqual(ids[0],7)
        allowed=np.zeros(30,dtype=bool);allowed[7]=True
        ids,_,n=index.query(u[7],c[7],k=5,allowed=allowed)
        self.assertEqual(ids.tolist(),[7])
        ids,_,n=index.query(u[7],c[7],allowed=np.zeros(30,dtype=bool))
        self.assertEqual(n,0)

    def test_spending_and_price_mix(self):
        d=pd.DataFrame({'value':[100000,200000,600000,800000,1500000,1900000,2500000,2900000,4000000,4900000],
                        'score':[1,10,1,10,1,10,1,10,1,10]})
        ref=d.iloc[[0,2,4,6,8]]
        chosen=matched_selection(d,'score',ref)
        self.assertEqual(len(chosen),5)
        self.assertLessEqual(chosen.value.sum(),ref.value.sum()+1)
        self.assertEqual(set(chosen.index),set(ref.index))

    def test_clusters_find_separated_groups_and_match_quality_measure(self):
        rng=np.random.default_rng(16)
        x=np.r_[rng.normal(-4,.1,(20,3)),rng.normal(4,.1,(20,3))]
        labels,centres,inertia,_=kmeans(x,k=2)
        self.assertEqual(len(set(labels[:20])),1)
        self.assertEqual(len(set(labels[20:])),1)
        self.assertNotEqual(labels[0],labels[-1])
        self.assertAlmostEqual(inertia,float(((x-centres[labels])**2).sum()))
        self.assertAlmostEqual(davies_bouldin(x,labels),davies_bouldin_score(x,labels))
        labels,centres,inertia,_=kmeans(np.ones((8,3)),k=3)
        self.assertEqual(inertia,0)
        self.assertTrue(np.isfinite(centres).all())

    def test_full_cluster_probe_matches_exact_for_new_query_and_mask(self):
        rng=np.random.default_rng(8)
        u=rng.normal(size=(40,6));u/=np.linalg.norm(u,axis=1,keepdims=True)
        c=rng.integers(0,20,size=(40,8),dtype=np.uint8)
        query=rng.normal(size=6);query/=np.linalg.norm(query)
        tokens=rng.integers(0,20,size=8,dtype=np.uint8)
        allowed=np.arange(40)%2==0
        index=ClusterSearch(u,c,k=4)
        ids,s,n=index.query(query,tokens,10,allowed,probes=4)
        eligible=np.flatnonzero(allowed)
        exact=similarities(query[None,:],tokens[None,:],u[eligible],c[eligible])[2][0]
        np.testing.assert_array_equal(ids,eligible[np.argsort(-exact,kind='stable')[:10]])
        self.assertEqual(n,20)
        ids,s,n=index.query(query,tokens,10,np.zeros(40,dtype=bool),probes=1)
        self.assertEqual(n,0)


if __name__=='__main__':unittest.main()
