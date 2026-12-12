"""Rank literal alternatives with calibrated QA scores and dialogue features."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from baseline import threshold_for
from candidates import mask_placeholders
from eda import NO_PRICE, VERTICALS
from features import CandidateSpan
from rerank_prices import context_fields


def locate_buyer_span(chat, value):
    for turn, (seller, text) in enumerate(chat.messages):
        if not seller:
            start = mask_placeholders(text).find(value)
            if start >= 0:
                return CandidateSpan(turn, start, start + len(value))
    return None


F1_WEIGHTS = {'Goods':.46,'Transport':.46,'Realty':.44,'Services':.40}


def ready(sources):
    return [[max(row.items(), key=lambda p:p[1], default=(NO_PRICE, -np.inf)) for row in source]
            for source in sources]


def cutoff(chats, best, fit):
    by_vertical = {v: [i for i in fit if chats[i].vertical==v] for v in VERTICALS}
    return [{v: threshold_for([chats[i] for i in idx], [r[i] for i in idx]) for v,idx in by_vertical.items()}
            for r in best]


def get_records(chats, sources, best, cut, indices, before=None):
    rows = {}
    for i in indices:
        chat = chats[i]
        v = chat.vertical
        winners = [r[i][0] if r[i][1]>=c[v] else NO_PRICE
                   for r,c in zip(best,cut,strict=True)]
        old = before[i] if before is not None else winners[-1]
        proposed = sorted({old, *winners})
        if len(proposed)<=1:
            continue
        prices = {}
        for price in proposed:
            if price!=NO_PRICE:
                span=locate_buyer_span(chat,price)
                if span:
                    prices[price]=span
        summary=context_fields(chat,list(prices.values()),list(prices))
        descriptions=dict(zip(prices,summary,strict=True))
        if len(summary) == 0:
            continue
        if NO_PRICE in proposed:
            descriptions[NO_PRICE]=np.max(summary,axis=0)
        candidates={}
        for price,vectors in descriptions.items():
            features=[price==NO_PRICE,price==old, winners.count(price), len(winners), len(proposed),
                      price in prices and any(price in p for p in prices if p!=price),
                      price in prices and any(p in price for p in prices if p!=price)]
            for s,pred,c in zip(sources,best,cut,strict=True):
                value=0. if price==NO_PRICE else np.clip(s[i].get(price,-40.)-c[v],-20.,20.)
                lead=np.clip(pred[i][1]-c[v],-20.,20.)
                peers=list(s[i].values())
                gap=np.clip(lead-(sorted(peers)[-2]-c[v]),0,20) if len(peers)>1 else 0
                features.extend([price==pred[i][0],value,lead,value-lead,gap])
            candidates[price]=np.r_[vectors,features]
        if old in candidates and len(candidates)>1:
            rows[i]=(old,candidates)
    return rows


def train(chats, rows):
    X,y,weights=[],[],[]
    for i,(_,group) in rows.items():
        chat=chats[i]
        if chat.target not in group:
            continue
        for opt,features in group.items():
            X.append(features)
            y.append(opt==chat.target)
            weights.append((2. if chat.vertical in ('Services','Realty') else 1.) / len(group))
    estimator = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=7, min_samples_leaf=24,
        l2_regularization=4, learning_rate=.05, random_state=930,
    )
    estimator.fit(X, y, sample_weight=weights)
    return estimator


def values(model, rows):
    objects=[(i,x,features) for i,(_,options) in rows.items() for x,features in options.items()]
    if not objects:
        return {}
    prob=model.predict_proba([features for _,_,features in objects])[:,1]
    result={}
    for (i,p,_),value in zip(objects,prob,strict=True):
        result.setdefault(i,{})[p]=value
    return result


def decide(chats, before, probs, minimum):
    results=before.copy()
    for i,p in probs.items():
        v=chats[i].vertical
        if v not in minimum:
            continue
        old=before[i]
        cost=F1_WEIGHTS[v]
        total=max(1.,sum(p.values()))
        utility={value:(ps/total-cost if value!=NO_PRICE else 0.) for value,ps in p.items()}
        candidate=max(utility,key=utility.get)
        if utility[candidate]-utility[old]>minimum[v]:
            results[i]=candidate
    return results
