# TODO

Planned work that is not yet implemented.

## Multi-stream synthesis

- **Per-species source level range.** `localisation.source_snr_db_range` is one
  global range for every species. Allow a range per species, since a frog and
  an owl are not heard at the same level from the same distance.
- **Correlated or synchronised negatives.** Negatives are drawn independently
  for each microphone's stream. Add an option for negatives that are shared
  point sources, with their own position, delay and spreading loss, so they
  appear in every stream the way positives do.
- **Source directionality.** Sources radiate equally in every direction.
