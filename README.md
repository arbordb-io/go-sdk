# ArborDB Go SDK

The Go client for [ArborDB](https://docs.arbordb.io). Store references to your own things (a type
and an id) with their features, then:

- **Search** them by likeness: keyword, vector, or both combined.
- **Recall** references related to all of your cues together, in context, based on what the
  engine has learned from use.
- **Learn** from use: tell the engine which results you actually used, and how it went.
- **Predict** which references are likely to come next given the ones in play.

## Install

```sh
go get github.com/apextinc/arbordb-go-sdk
```

```go
import arbor "github.com/apextinc/arbordb-go-sdk"
```

## Example

```go
package main

import (
	"context"
	"fmt"
	"log"
	"os"

	arbor "github.com/apextinc/arbordb-go-sdk"
)

func main() {
	ctx := context.Background()

	// One client per process and namespace: it pools connections.
	client, err := arbor.NewClientContext(ctx, arbor.Config{
		Addr:      os.Getenv("ARBOR_ADDR"), // <slug>.instances.arbordb.io:7474
		Token:     os.Getenv("ARBOR_API_KEY"),
		Namespace: "support",
	})
	if err != nil {
		log.Fatal(err)
	}
	defer client.Close()

	// Upsert: store a reference with its features. One reference is one atom: re-upserting it
	// updates it, and Delete removes it.
	items := []struct{ typ, id, text string }{
		{"ticket", "t-1001", "Refund requested after a failed card charge"},
		{"ticket", "t-1002", "Invoice shows the wrong billing address"},
		{"product", "plan-pro", "Pro plan billing and invoices"},
		{"customer", "c-77", "Customer asked about refunds"},
		{"event", "e-9", "Card charge failed at checkout"},
	}
	for _, it := range items {
		if _, err := client.UpsertAtom(ctx, &arbor.UpsertRequest{
			RefType: it.typ,
			RefID:   []byte(it.id),
			Sparse:  arbor.Tokenize(it.text),
		}); err != nil {
			log.Fatal(err)
		}
	}

	// Search: a keyword lookup. Add an Embedding for vector or combined search.
	res, err := client.Search(ctx, &arbor.SearchRequest{Terms: arbor.QueryTerms("refund"), Limit: 5})
	if err != nil {
		log.Fatal(err)
	}
	for _, hit := range res.Hits {
		fmt.Printf("search: %s/%s score=%.3f\n", hit.RefType, hit.RefID, hit.Score)
	}

	// Recall: everything in play at once, in a fresh episode so it can learn.
	rec, err := client.Recall(ctx, &arbor.RecallRequest{
		Cues: []arbor.Cue{
			{Terms: arbor.QueryTerms("refund for a failed charge")},
			{Ref: &arbor.Ref{Type: "ticket", ID: []byte("t-1001")}},
		},
		Limit:      10,
		NewEpisode: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	for _, hit := range rec.Hits {
		fmt.Printf("recall: %s/%s learned=%v\n", hit.RefType, hit.RefID, hit.Learned)
	}

	// Learn: name what you actually used, say how it went, and close the episode.
	if _, err := client.Learn(ctx, &arbor.LearnRequest{
		Episode: rec.EpisodeID,
		DrewOn:  []arbor.Ref{{Type: "ticket", ID: []byte("t-1002")}},
		Reward:  arbor.RewardOf(1),
		Close:   true,
	}); err != nil {
		log.Fatal(err)
	}

	// Predict: which references are likely to come next, given the ones in play.
	p, err := client.PredictShare(ctx, &arbor.PredictShareRequest{
		Cues: []arbor.Ref{{Type: "ticket", ID: []byte("t-1001")}},
	})
	if err != nil {
		log.Fatal(err)
	}
	if p.Status == arbor.PredictAnswered {
		fmt.Printf("likely next: %s/%s (share %.2f)\n", p.Hits[0].RefType, p.Hits[0].RefID, p.Hits[0].Share)
	} else {
		fmt.Println("no prediction:", p.Status) // ambiguous, no-information, ...
	}
}
```

Recall is always contextual: learned results come first, then what the cues found directly. A
new namespace has nothing learned yet, so Recall starts by returning what the cues find, and
improves as you teach it.

A prediction share is the relative part of this answer; shares of the full answer sum to 1
(returned hits sum to less when Truncated). It is not calibrated, so do not compare shares across
predictions. A prediction may decline (ambiguous, or no information), and it costs more than
Recall. A key's generation is opaque: it increases when learned state for the key changes, and you
compare it only via MinGeneration.

## Documentation

Guides and concepts: [docs.arbordb.io](https://docs.arbordb.io). API reference:
[pkg.go.dev/github.com/apextinc/arbordb-go-sdk](https://pkg.go.dev/github.com/apextinc/arbordb-go-sdk).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
