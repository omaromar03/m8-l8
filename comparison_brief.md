# Comparison Brief — Module 8 Lab

## Metrics Table

| Retriever | recall@5 | recall@10 |  MRR | factoid recall@5 | paraphrastic recall@5 |
| --------- | -------: | --------: | ---: | ---------------: | --------------------: |
| BM25      |     0.55 |      0.63 | 0.53 |             1.00 |                  0.10 |
| Dense     |     0.90 |      0.93 | 0.67 |             0.83 |                  0.97 |
| Hybrid    |     0.85 |      0.98 | 0.67 |             1.00 |                  0.70 |

## Where BM25 Wins

BM25 performed strongest on factoid-style queries. The results show this clearly because BM25 reached 1.00 recall@5 and 1.00 recall@10 on factoid queries. This means every factoid gold document appeared in the top results. BM25 works well in these cases because factoid queries usually contain exact technical words, identifiers, platform names, or distinctive phrases that also appear directly in the target document.

One BM25 win pattern is when the query includes a rare technical keyword. In this situation, BM25 can match the exact word in the title, question text, or answer text. Dense retrieval may understand the general topic, but it can sometimes rank a semantically similar document higher than the exact one.

Another BM25 win pattern is when the query is close to the wording of the original Stack Exchange post. Since BM25 depends on lexical overlap, it is very effective when the user’s question uses the same surface vocabulary as the document.

## Where Dense Wins

Dense retrieval performed much better on paraphrastic queries. Dense achieved 0.97 paraphrastic recall@5 and 1.00 paraphrastic recall@10, while BM25 only achieved 0.10 paraphrastic recall@5 and 0.27 paraphrastic recall@10. This shows that dense retrieval was much better when the query and document used different wording but had the same meaning.

One dense win pattern is when the query asks about a concept in natural language instead of using the exact technical terms from the document. Dense search can still retrieve the correct document because embeddings capture semantic similarity.

Another dense win pattern is when the question is rewritten or paraphrased. BM25 may miss the document because the exact words are different, but dense retrieval can connect the query to the correct answer based on meaning.

## Alpha Recommendation

For this corpus, I recommend using a hybrid alpha of 0.5 as the default. Hybrid retrieval achieved the best recall@10 overall at 0.98, while keeping factoid recall@5 at 1.00. This means the hybrid retriever kept BM25’s strength on exact-match factoid queries while also improving coverage on paraphrastic queries compared with BM25 alone.

However, dense retrieval had the best recall@5 overall at 0.90 and the best paraphrastic recall@5 at 0.97. Because of that, if the product expects mostly natural-language or paraphrased user questions, I would consider using a slightly higher dense weight. A practical alpha range would be around 0.4 to 0.5, because the system still needs BM25 for exact technical keywords but should not lose dense retrieval’s semantic strength.

## Schema Choice: Cosine vs Dot Product

The schema uses `vectorIndexConfig.distance = "cosine"`. This is a good choice for sentence-transformer embeddings because cosine similarity compares the direction of vectors instead of depending heavily on vector magnitude. If all-MiniLM-L6-v2 embeddings are normalized, dot product and cosine similarity can produce very similar rankings. Still, cosine is safer as a general retrieval setting because it generalizes better when vector lengths vary or when the embedding pipeline changes later.
