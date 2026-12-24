# API reference

## Backends

```@docs
AutoIRDiff
AutoIRDiffForward
Revolve
```

## Reverse mode

```@docs
prepare_gradient
value_and_gradient
value_and_gradient!
gradient
gradient!
prepare_pullback
prepare_pullback_inplace
value_and_pullback
value_and_pullback!
pullback
pullback!
prepare_ad
```

## Forward mode

```@docs
prepare_pushforward
prepare_pushforward_inplace
value_and_pushforward
value_and_pushforward!
pushforward
pushforward!
TangentBatch
value_and_pushforward_batch
value_and_pushforward_batch!
pushforward_batch
pushforward_batch!
```

## Rules

```@docs
find_rules
CallRules
AvailableRule
@import_chainrule
@ignore_rules
IRDiffRuleConfig
IRDiffRevConfig
```

`Const`, `Active`, `Duplicated` and `DuplicatedNoNeed` are the annotations of EnzymeCore, exported again for the rules.

## Plans

What the preparations hold. The fields and the parameters of these types may change with any version.

```@docs
ADPrep
CompiledADPlan
StaticADPlan
ForwardADPrep
ForwardADPlan
StaticForwardADPlan
static_prep
clear_plan_cache!
IRDiffStructurizationError
IRDiffConfig
```

## Activities and shadows

```@docs
ActivityKind
ACT_CONST
ACT_ACTIVE
ACT_DUPLICATED
ACT_MIXED
Mixed
classify_type
is_inactive_type
make_shadow
zero_shadow!
accumulate_tangent
accumulate_tangent!
```

## Tape

Used by the generated code, and internal.

```@docs
Stack
Tape
TapeLayout
TapeSlot
get_stack
push_tape!
pop_tape!
reset!
checkpoint_ptrs
restore_ptrs!
```
