def fuse(*result_lists, k=60):
    scores, docs = {}, {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            scores[doc.id] = scores.get(doc.id, 0) + 1 / (k + rank)
            docs[doc.id] = doc

    return [
        docs[i]
        for i in sorted(scores, key=scores.get, reverse=True)
    ]