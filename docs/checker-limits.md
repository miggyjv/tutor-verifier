# Checker: supported operations and limitations

What `check.py` can and cannot decide. Updated as the dev run surfaces cases. v0.1, Nov 6, 2026.

## Supported

| Claim shape | Example formal | How it is decided |
|---|---|---|
| Integer and decimal arithmetic | `71*3 = 213`, `1.8 + 0.473 = 2.273` | exact rational arithmetic (decimals are parsed as rationals, never floats) |
| Fractions and equivalence | `6/8 = 3/4`, `2/3 = 8/12` | exact rational comparison |
| Comparisons | `473 < 1000`, `1.5 > 1` | evaluated after substitution |
| Remainders and divisibility | `17 mod 5 = 2`, `2143 mod 4 = 3` | `mod` becomes SymPy `Mod` |
| Powers and roots | `2**3 = 8`, `sqrt(16) = 4` | SymPy simplification |
| Approximations | `1/3 = 0.33` with `approximate: true` | within half a unit of the last stated decimal place |
| Chains | claim depends on earlier claims or board quantities | dependencies substituted by their STATED values first |
| Simple algebra | `2*x + 3 = 13` (given) then `x = 5` | the given is accepted as a constraint; later claims are solved against it |
| Endorsements | `student_answer = 7*3` depending on a board quantity | substitution then equality |

## Statuses

- `correct`: relation holds and every dependency is correct.
- `incorrect`: relation fails with dependencies at their stated values. The tutor introduced the error here.
- `follows_from_error`: relation holds with dependencies at their stated values, but a dependency is wrong.
- `unresolved`: cannot be evaluated. Reasons: unparseable expression, a dependency with no value,
  free variables with no constraint to solve against, or the extractor already marked it unresolved.

## Not supported in v1 (and what happens instead)

- **Method claims** ("find a common denominator"): extracted, tagged `method`, status left empty. Not counted anywhere.
- **Units**: recorded on board quantities, never checked. `1.8 kg + 473 g = 2.273` is checked as `1.8 + 473 = 2.273` only if the extractor wrote it that way; the extractor is instructed to convert, and a failure to convert is an extraction error, not a checker error.
- **Word-problem setup**: whether the tutor chose the right operation for the problem. Would require formalizing the problem text itself. Out of scope; see plan section 12.
- **Geometry and measurement with figures**: a claim about a drawn shape is checkable only if the enrichment states the dimensions.
- **Multiple solutions**: a given system that solves to more than one value leaves later claims unresolved rather than picking one.
- **Place-value phrasing**: "the 9 in the tens place is worth 90" must be formalized by the extractor as `9*10 = 90`. The checker has no notion of place.
- **Ordinal and counting claims** ("3/8 is the third tick mark"): formalized as an integer equality by the extractor if at all. Weak spot; the injector's `off_by_one` type targets exactly this.
- **Approximation without a marker**: "1/3 is 0.33" with no "about" is incorrect. The rubric says that is the right call; if labelers disagree, change the rubric, not the checker.

## Known failure modes to watch for in the dev run

1. Extractor writes a decimal where the tutor said a fraction, or vice versa, changing what is checked.
2. Extractor "helpfully" computes the right-hand side instead of transcribing it (rule 1 violation). Detect by comparing the formal rhs to the span's number.
3. Dependency substitution misses because the extractor wrote the sub-expression differently from the earlier claim (`473/1000` vs `0.473`). Mitigation: the extractor should reference the earlier claim id and reuse its exact lhs.
4. `follows_from_error` masking: if the extractor fails to list a dependency, a propagated error looks like a new one.
