# Replica assignment: the protocol step that is not implemented

The comparison module works on evidence files. To run replication through the
coordinator, three registry rules have to change. This note records the design so the
next implementation does not rediscover it.

## What blocks it today

`text_dispatch_tasks` enforces one task per coordinate and `works` enforces one work per
`work_id`, which is derived from the coordinate. Two replicas of the same segment
therefore collide: the second submission is a duplicate, not a replica.

## Proposed schema (version 10)

* `tasks` and `works` gain `replica INTEGER NOT NULL DEFAULT 0`;
* the uniqueness key becomes `(coordinate_digest, replica)` instead of the coordinate
  alone;
* a task registration takes `replicas: int = 1` and creates slots `0..replicas-1` with
  the same descriptor except the slot label;
* submission addresses a slot; a work is settled only when its coordinate has enough
  agreeing replicas.

## Assignment flow

1. The operator registers a segment with `replicas=2` (or 3).
2. The coordinator hands slot 0 to one worker and slot 1 to another, chosen so the two
   workers are not the same account, and ideally not the same operator.
3. Each worker trains the same segment and submits evidence for its slot.
4. When all slots of the coordinate are present, `replication.compare_replicas` decides:
   * agree within the policy tolerance → the coordinate is settleable, each replica is
     paid its share of the weight (or one paid, one refunded bond — an economic choice,
     not a technical one);
   * disagree → the coordinate is frozen, workers keep their bonds, and the disputed
     segment goes to arbitration.
5. Arbitration replays only that segment on CPU float64. The replica whose delta is
   furthest from the referee loses its bond; the others are paid.

## Who chooses pairs

Choosing replicas after submissions are visible invites collusion: a worker could wait,
see an honest result, and copy it. The pair for a coordinate must be fixed before any
result exists (commit-reveal or a coordinator-chosen assignment), otherwise the whole
scheme reduces to "copy the first honest submission".

## Economics

* two replicas double the compute for the same weight: the reward per replica is half,
  or the weight doubles and the cap absorbs it — a tokenomics decision;
* a bond per replica must exceed the value of a caught disagreement, otherwise copying
  is rational;
* with only two replicas, a disagreement cannot say which side is wrong; three replicas
  let the comparison name an outlier and give a majority for settlement.

## What the prototype already proves

* honest replicas across models and operating systems agree at 0.11–0.14 of a 1e-4
  tolerance on 32-step segments;
* a one-step skip (6.4e-04) is flagged at 6.4x with the correct outlier when three
  replicas exist;
* the tolerance policy refuses segment lengths where no honest tolerance exists.

The missing piece is admission of replica slots, not measurement or comparison.
