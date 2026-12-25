"""Checks against the stored results without loading or sampling a model."""
import io
import json
import sys
import unittest
import numpy as np
import pandas as pd

from .probe import OUT,HERE,IDENT,VECTORS,metrics,roster

TOL=1e-12


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=TOL)


def read(name):
    return json.loads((OUT/name).read_text(encoding="utf8"))


class Task2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta=read("manifest.json")
        cls.df=pd.read_csv(OUT/"pairs.csv",float_precision="round_trip")
        cls.blocks={}
        for n in (50,100):
            with np.load(OUT/f"paired_N{n}.npz",allow_pickle=False) as v:
                cls.blocks[n]=dict(v)

    def test_task1_roster(self):
        expected={(n,l,str(a),s) for n in (50,100) for l in (100,1000)
                  for a in (0,2*n//5,4*n//5,n,"uniform") for s in (11,17,29)}
        models=self.meta["models"]
        lock=json.loads((HERE/"task1_index.json").read_text())
        self.assertEqual(set(self.df[IDENT].itertuples(index=False,name=None)),expected)
        self.assertEqual(len(set(m["weights_sha256"] for m in models)),60)
        self.assertEqual(len(models),60)
        for r,m in zip(roster(),models,strict=True):
            self.assertEqual(m["config"],r.record())
            self.assertEqual(m["checkpoint_sha256"],lock[r.key]["sha256"])
            self.assertEqual(m["step"],1000)
            self.assertEqual(m["architecture"]["width"],16)
            self.assertEqual(set(m["split_hashes"]),{"train","test","validation"})
            self.assertEqual(sum(m["training_input_counts"]),1000*r.length)
            g=self.df[self.df.run_id==r.key]
            np.testing.assert_array_equal(g.input_count,m["training_input_counts"][1:-1])

    def test_index_and_paths(self):
        self.assertEqual(self.meta["positions"],[0,1,2])
        self.assertFalse(self.meta["masking"] or self.meta["bos"])
        self.assertEqual(self.meta["temperature"],1)
        for n,z in self.blocks.items():
            np.testing.assert_array_equal(z["x"],range(1,n))
            np.testing.assert_array_equal(z["y"],range(n+1))
            for x in range(1,n):
                self.assertEqual(z["h_minus"][x-1].tolist(),[x,x-1,x])
                self.assertEqual(z["h_plus"][x-1].tolist(),[x,x+1,x])
                p=np.zeros(n+1)
                p[x-1],p[x+1]=x/n,1-x/n
                close(z["P_x"][:,x-1],np.tile(p,(30,1)))

    def test_normalization_and_independent_tv(self):
        def dist(a,b):
            return 1-np.minimum(a,b).sum(axis=-1)
        for n,z in self.blocks.items():
            a,b,p=(z[k] for k in VECTORS)
            for v in (a,b,p):
                self.assertEqual(v.shape,(30,n-1,n+1))
                self.assertEqual(v.dtype,np.float64)
                self.assertTrue(np.isfinite(v).all() and v.min()>=0 and v.max()<=1)
                close(v.sum(-1),1)
            self.assertTrue((a>0).all() and (b>0).all())
            d,em,ep,m=dist(a,b),dist(a,p),dist(b,p),dist((a+b)/2,p)
            e=(em+ep)/2
            for k,v in dict(D=d,E=e,TV_minus=em,TV_plus=ep,TV_average=m,gap=e-m,
                            pair_floor=d/2,excess=e-d/2).items():
                close(z[k],v)
            self.assertTrue((d<=2*e+TOL).all() and (e>=m-TOL).all() and (e-m<=d/2+TOL).all())

    def test_three_formats(self):
        self.assertEqual(len(self.df),4440)
        for n,z in self.blocks.items():
            b=read(f"paired_N{n}.json")
            df=self.df[self.df.N==n]
            long=pd.read_csv(OUT/f"probabilities_N{n}.csv",float_precision="round_trip",dtype={"start":str})
            self.assertEqual(len(long),30*(n-1)*(n+1))
            self.assertEqual(json.loads(z["models_json"].item()),b["models"])
            self.assertEqual(b["models"],[m for m in self.meta["models"] if m["config"]["n"]==n])
            for k,v in z.items():
                if k!="models_json":
                    np.testing.assert_array_equal(v,b[k])
                if v.ndim==3:
                    np.testing.assert_array_equal(v.ravel(),long[k])
                if v.shape==(30,n-1):
                    np.testing.assert_array_equal(v.ravel(),df[k])
            for k in ("L","seed","start","run_id"):
                np.testing.assert_array_equal(df[k],np.repeat(z[k],n-1))
            np.testing.assert_array_equal(df.x,np.tile(z["x"],30))
            for k in IDENT+["x"]:
                np.testing.assert_array_equal(long[k],np.repeat(df[k],n+1))
            np.testing.assert_array_equal(long.y,np.tile(z["y"],len(df)))

    def test_aggregate_and_sd(self):
        seeds=pd.read_csv(OUT/"by_seed.csv").set_index(IDENT).sort_index()
        starts=pd.read_csv(OUT/"by_start.csv").set_index(IDENT[:-1])
        states=pd.read_csv(OUT/"by_state.csv").set_index(IDENT[:-1]+["x"]).sort_index()
        self.assertEqual(len(seeds),60)
        self.assertEqual(len(starts),20)
        self.assertTrue((starts.n_seeds==3).all())
        for key,g in self.df.groupby(IDENT[:-1]):
            for k in ("D","E"):
                a=g[k].to_numpy().reshape(3,-1)
                close(states.loc[key,k+"_mean"].values,a.mean(axis=0))
                close(states.loc[key,k+"_sd"].values,a.std(axis=0,ddof=1))
                for stat,v in [("mean",a.mean(axis=1)),("max",a.max(axis=1))]:
                    col=k+"_"+stat
                    close(seeds.loc[key,col].values,v)
                    close(starts.loc[key,col+"_mean"],v.mean())
                    close(starts.loc[key,col+"_sd"],v.std(ddof=1))

    def test_counts_and_rank_correlations(self):
        seeds=pd.read_csv(OUT/"by_seed.csv").set_index(IDENT)
        for key,g in self.df.groupby(IDENT):
            self.assertTrue((g.input_count>=0).all())
            for k in ("D","E"):
                v=g[["input_count",k]].corr(method="spearman").iloc[0,1]
                close(seeds.loc[key,"rho_"+k],v)
            self.assertEqual(seeds.loc[key,"unseen"],(g.input_count==0).sum())

    def test_inference_log(self):
        r=read("validation.json")
        self.assertEqual((r["pairs"],r["predictions"],r["verified_split_hashes"]),(4440,8880,180))
        self.assertEqual(len(r["checks"]),60)
        for row in r["checks"]:
            self.assertEqual(row["triangle_violations"],0)
            self.assertGreaterEqual(row["min_2E_minus_D"],-TOL)
            self.assertLessEqual(max(row[k] for k in ("max_single_delta","max_lookup_delta","max_sum_error")),TOL)

    def test_copy_penultimate(self):
        for n in (50,100):
            a,b=np.eye(n+1)[[n//2-1]],np.eye(n+1)[[n//2+1]]
            t=metrics(a,b,(a+b)/2)
            for k,v in dict(D=1,E=.5,TV_average=0,gap=.5,excess=0).items():
                close(t[k],v)

    def test_agreement_can_be_wrong(self):
        a,b,p=np.eye(3)
        t=metrics(b[None],b[None],((a+p)/2)[None])
        close(t["D"],0)
        close(t["E"],1)


if __name__=="__main__":
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    print(stream.getvalue())
    (OUT/"tests.txt").write_text(stream.getvalue(),encoding="utf8")
    sys.exit(int(not r.wasSuccessful()))
