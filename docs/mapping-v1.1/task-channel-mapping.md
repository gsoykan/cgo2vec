# Channel mapping per downstream task

Inputs and outputs of the three downstream tasks, with the CGO observation triple of each
channel. Sources:

- Channel sets: `src/data/components/channels.py`
- Task settings: `configs/data/greenlight*.yaml`
- Mapping: `configs/mapping/variable_cgo_mapping_v0.1.yaml` (forecast) and
  `variable_cgo_mapping_v0.2.yaml` (imputation, yield). v0.2 adds the crop block. The rows
  that both versions share are identical.
- `FoI2 (v1.0)` column: `configs/mapping/variable_cgo_mapping_v1.0.yaml`. Team proposal, first
  written as the "qualifier" of v0.3 and renamed `FoI2` in v1.0. It adds one existing CGO class to three channels, in all three
  tasks: `iGlob` → `Sunlight`, `uIntLamp` → `Canopy`, `tSoOut` → `Ground`. All three classes
  have an RDF2Vec vector. The FoI, Property and Mapping columns stay as in v0.1/v0.2.
- `FoI2 (v1.1 proposal)` column: v1.0 plus `Canopy` on `rParGhSun`. See note 5.
- `Actuator (v1.1 proposal)` column: a fourth role, the device that controls the channel's
  quantity, after `sosa:Actuator`. See note 6.
- The v1.1 proposal is v1.0 plus these two columns and two corrections in the FoI and
  Property columns: `tGroPipe` → `GrowingHeatingPipe` (note 2) and `rParGhSun` → `PAR`
  (note 7). Note 8 gives the checks and the alternatives that were tried. v1.1 is the new
  mapping of Phase 2. Its file is
  `configs/mapping/variable_cgo_mapping_v1.1.yaml`.
- Descriptions and units: the description and unit header rows of the GreenLight CSV.

Mapping column:

- **direct**: the CGO term means exactly this.
- **approx.**: the nearest available CGO term.
- **gap**: CGO has no adequate term. The leg is left empty.

## 1. Forecast

`gt_base`, 5 min steps, 192 steps (16 h) in, 96 steps (8 h) out.

| I/O | Channel | Description | FoI | Property | FoI2 (v1.0) | FoI2 (v1.1 proposal) | Actuator (v1.1 proposal) | Unit | Mapping |
|---|---|---|---|---|---|---|---|---|---|
| I | `iGlob` | Outdoor global solar radiation | `WeatherCircumstance` | `Radiation` | `Sunlight` | `Sunlight` | — | W m⁻² | direct |
| I | `tOut` | Outdoor air temperature | `Air` | `Temperature` | — | — | — | °C | direct |
| I | `vpOut` | Outdoor vapour pressure | `Air` | `AbsoluteHumidity` | — | — | — | Pa | approx. |
| I | `co2Out` | Outdoor CO₂ concentration | `Air` | `CO2` | — | — | — | mg m⁻³ | approx. |
| I | `wind` | Outdoor wind speed | `WeatherCircumstance` | `Wind` | — | — | — | m s⁻¹ | approx. |
| I | `tSky` | Apparent sky temperature | — | `Temperature` | — | — | — | °C | gap |
| I | `tSoOut` | Soil temperature at 2 m depth | — | `Temperature` | `Ground` | `Ground` | — | °C | gap |
| I | `hElevation` | Site elevation, static per site | `Greenhouse` | `Altitude` | — | — | — | m | direct |
| I | `isDay` | Day/night switch for control | — | — | — | — | — | – | gap |
| I | `isDaySmooth` | Smoothed day/night switch | — | — | — | — | — | – | gap |
| I | `dayRadSum` | Daily sum of outdoor global radiation | `WeatherCircumstance` | `Radiation` | — | — | — | MJ m⁻² | approx. |
| I/O | `tAir` | Greenhouse air temperature, below the screen | `GreenhouseAir` | `Temperature` | — | — | `HeatingPipe` | °C | direct |
| I/O | `vpAir` | Greenhouse air vapour pressure | `GreenhouseAir` | `AbsoluteHumidity` | — | — | `VentilationWindow` | Pa | approx. |
| I/O | `co2Air` | Greenhouse air CO₂ concentration | `GreenhouseAir` | `CO2` | — | — | `CO2EnrichmentSystem` | mg m⁻³ | direct |
| I | `uShScr` | External shading screen closure, 0–1 | `ShadeScreen` | — | — | — | — | – | approx. |
| I | `uBlScr` | Blackout screen closure, 0–1 | `BlackoutCurtain` | — | — | — | — | – | approx. |
| I | `uRoof` | Roof ventilation opening, 0–1 | `VentilationWindow` | — | — | — | — | – | approx. |
| I | `uLamp` | Top lights on/off | `LightingSystem` | — | — | — | — | – | approx. |
| I | `uIntLamp` | Interlights on/off | `LightingSystem` | — | `Canopy` | `Canopy` | — | – | approx. |
| I | `uExtCo2` | External CO₂ source control, 0–1 | `CO2EnrichmentSystem` | — | — | — | — | – | approx. |
| I | `tPipe` | Pipe-rail heating pipe temperature | `HeatingPipe` | `Temperature` | — | — | `Boiler` | °C | direct |
| I | `rParGhSun` | Solar PAR above the canopy | `GreenhouseAir` | `Radiation`, v1.1 proposal: `PAR` | — | `Canopy` | `ShadeScreen` | W m⁻² | approx. |
| I | time features (4) | sin/cos of time of day and day of year | — | — | — | — | — | – | no prior |

`tAir`, `vpAir` and `co2Air` are inputs for the past 16 h and outputs for the next 8 h.

## 2. Imputation

`sensor_core`, 5 min steps, 16 h window, 8 h block outages, 20 % of the cells hidden.

- **I**: always observed, never hidden.
- **I/O**: can be hidden. The model reconstructs it, and it is scored.
- **I/O\***: can be hidden, but it is not scored.

| I/O | Channel | Description | FoI | Property | FoI2 (v1.0) | FoI2 (v1.1 proposal) | Actuator (v1.1 proposal) | Unit | Mapping |
|---|---|---|---|---|---|---|---|---|---|
| I/O | `iGlob` | Outdoor global solar radiation | `WeatherCircumstance` | `Radiation` | `Sunlight` | `Sunlight` | — | W m⁻² | direct |
| I/O\* | `tOut` | Outdoor air temperature | `Air` | `Temperature` | — | — | — | °C | direct |
| I/O | `vpOut` | Outdoor vapour pressure | `Air` | `AbsoluteHumidity` | — | — | — | Pa | approx. |
| I/O\* | `co2Out` | Outdoor CO₂ concentration | `Air` | `CO2` | — | — | — | mg m⁻³ | approx. |
| I/O | `wind` | Outdoor wind speed | `WeatherCircumstance` | `Wind` | — | — | — | m s⁻¹ | approx. |
| I/O | `tSky` | Apparent sky temperature | — | `Temperature` | — | — | — | °C | gap |
| I/O\* | `tSoOut` | Soil temperature at 2 m depth | — | `Temperature` | `Ground` | `Ground` | — | °C | gap |
| I/O | `tAir` | Greenhouse air temperature, below the screen | `GreenhouseAir` | `Temperature` | — | — | `HeatingPipe` | °C | direct |
| I/O | `vpAir` | Greenhouse air vapour pressure | `GreenhouseAir` | `AbsoluteHumidity` | — | — | `VentilationWindow` | Pa | approx. |
| I/O | `co2Air` | Greenhouse air CO₂ concentration | `GreenhouseAir` | `CO2` | — | — | `CO2EnrichmentSystem` | mg m⁻³ | direct |
| I/O | `tPipe` | Pipe-rail heating pipe temperature | `HeatingPipe` | `Temperature` | — | — | `Boiler` | °C | direct |
| I/O | `tGroPipe` | Grow-pipe heating pipe temperature | `HeatingPipe`, v1.1 proposal: `GrowingHeatingPipe` | `Temperature` | — | — | `Boiler` | °C | approx. |
| I | `uShScr` | External shading screen closure, 0–1 | `ShadeScreen` | — | — | — | — | – | approx. |
| I | `uBlScr` | Blackout screen closure, 0–1 | `BlackoutCurtain` | — | — | — | — | – | approx. |
| I | `uRoof` | Roof ventilation opening, 0–1 | `VentilationWindow` | — | — | — | — | – | approx. |
| I | `uLamp` | Top lights on/off | `LightingSystem` | — | — | — | — | – | approx. |
| I | `uIntLamp` | Interlights on/off | `LightingSystem` | — | `Canopy` | `Canopy` | — | – | approx. |
| I | `uExtCo2` | External CO₂ source control, 0–1 | `CO2EnrichmentSystem` | — | — | — | — | – | approx. |
| I | time features (4) | sin/cos of time of day and day of year | — | — | — | — | — | – | no prior |

`tOut`, `co2Out` and `tSoOut` are not scored. Simple baselines recover them with R² > 0.99,
so they cannot test the ontology.

## 3. Yield

`gt_base_crop`, hourly steps, 168 h in, the mean harvest rate over the next 168 h out.

| I/O | Channel | Description | FoI | Property | FoI2 (v1.0) | FoI2 (v1.1 proposal) | Actuator (v1.1 proposal) | Unit | Mapping |
|---|---|---|---|---|---|---|---|---|---|
| I | `iGlob` | Outdoor global solar radiation | `WeatherCircumstance` | `Radiation` | `Sunlight` | `Sunlight` | — | W m⁻² | direct |
| I | `tOut` | Outdoor air temperature | `Air` | `Temperature` | — | — | — | °C | direct |
| I | `vpOut` | Outdoor vapour pressure | `Air` | `AbsoluteHumidity` | — | — | — | Pa | approx. |
| I | `co2Out` | Outdoor CO₂ concentration | `Air` | `CO2` | — | — | — | mg m⁻³ | approx. |
| I | `wind` | Outdoor wind speed | `WeatherCircumstance` | `Wind` | — | — | — | m s⁻¹ | approx. |
| I | `tSky` | Apparent sky temperature | — | `Temperature` | — | — | — | °C | gap |
| I | `tSoOut` | Soil temperature at 2 m depth | — | `Temperature` | `Ground` | `Ground` | — | °C | gap |
| I | `hElevation` | Site elevation, static per site | `Greenhouse` | `Altitude` | — | — | — | m | direct |
| I | `isDay` | Day/night switch for control | — | — | — | — | — | – | gap |
| I | `isDaySmooth` | Smoothed day/night switch | — | — | — | — | — | – | gap |
| I | `dayRadSum` | Daily sum of outdoor global radiation | `WeatherCircumstance` | `Radiation` | — | — | — | MJ m⁻² | approx. |
| I | `tAir` | Greenhouse air temperature, below the screen | `GreenhouseAir` | `Temperature` | — | — | `HeatingPipe` | °C | direct |
| I | `vpAir` | Greenhouse air vapour pressure | `GreenhouseAir` | `AbsoluteHumidity` | — | — | `VentilationWindow` | Pa | approx. |
| I | `co2Air` | Greenhouse air CO₂ concentration | `GreenhouseAir` | `CO2` | — | — | `CO2EnrichmentSystem` | mg m⁻³ | direct |
| I | `uShScr` | External shading screen closure, 0–1 | `ShadeScreen` | — | — | — | — | – | approx. |
| I | `uBlScr` | Blackout screen closure, 0–1 | `BlackoutCurtain` | — | — | — | — | – | approx. |
| I | `uRoof` | Roof ventilation opening, 0–1 | `VentilationWindow` | — | — | — | — | – | approx. |
| I | `uLamp` | Top lights on/off | `LightingSystem` | — | — | — | — | – | approx. |
| I | `uIntLamp` | Interlights on/off | `LightingSystem` | — | `Canopy` | `Canopy` | — | – | approx. |
| I | `uExtCo2` | External CO₂ source control, 0–1 | `CO2EnrichmentSystem` | — | — | — | — | – | approx. |
| I | `tPipe` | Pipe-rail heating pipe temperature | `HeatingPipe` | `Temperature` | — | — | `Boiler` | °C | direct |
| I | `rParGhSun` | Solar PAR above the canopy | `GreenhouseAir` | `Radiation`, v1.1 proposal: `PAR` | — | `Canopy` | `ShadeScreen` | W m⁻² | approx. |
| I | `cBuf` | Carbohydrate buffer of the crop | `Canopy` | `Sugar` | — | — | — | mg CH₂O m⁻² | approx. |
| I | `cLeaf` | Carbohydrates in the leaves | `Leaf` | `Biomass` | — | — | — | mg CH₂O m⁻² | direct |
| I | `cStem` | Carbohydrates in the stems | `Stem` | `Biomass` | — | — | — | mg CH₂O m⁻² | direct |
| I | `cFruit` | Carbohydrates in the fruit | `Fruit` | `Biomass` | — | — | — | mg CH₂O m⁻² | direct |
| I | `tCanSum` | Crop temperature sum | `Canopy` | `Temperature` | — | — | — | °C·day | approx. |
| I | time features (4) | sin/cos of time of day and day of year | — | — | — | — | — | – | no prior |
| O | `mcFruitHar` | Fruit harvest rate, mean over the next 168 h | `Fruit` | `Harvest` | — | — | — | mg CH₂O m⁻² s⁻¹ | approx., unused |

`mcFruitHar` is never an input. The mapping file lists it, but the model does not use that
entry. Only input channels get a prior.

## Notes

1. **The unit does not reach the model.** Under v0.1/v0.2 the model receives the FoI and
   Property concept ids (`concept_ids[N, 2]`). Under v1.0 it also receives `FoI2`
   (`concept_ids[N, 3]`). Under v1.1 it also receives `Actuator`. `concept_ids` has four columns for every mapping, with an empty slot where a file has no `Actuator`. The
   unit column is for documentation and checks.
2. **Channels with the same concepts in every role get the same prior.**
   - Forecast, v0.1: `uLamp` = `uIntLamp`, `tSky` = `tSoOut`, `iGlob` = `dayRadSum`.
   - Imputation, v0.2: `uLamp` = `uIntLamp`, `tSky` = `tSoOut`, `tPipe` = `tGroPipe`.
   - Yield, v0.2: the three forecast pairs.
   - Under v1.0, `FoI2` splits `iGlob`/`dayRadSum`, `uLamp`/`uIntLamp` and `tSky`/`tSoOut`.
     Forecast and yield then have no identical pair. Imputation keeps one:
     `tPipe` = `tGroPipe`.
   - The v1.1 proposal maps `tGroPipe` to `GrowingHeatingPipe`, which splits
     `tPipe`/`tGroPipe`. Under the proposal no task has an identical pair, under `sum` or
     under `concat`.
   - `cLeaf`, `cStem` and `cFruit` have different ids. The v0.2 header states that their
     embeddings are nearly identical (pairwise cosine about 0.996 under RDF2Vec). This
     note does not measure that.
3. **Inputs without a prior:** `isDay`, `isDaySmooth` and the time features. The mask
   sets their prior to zero.
4. **Slide 10 of the final deck disagrees with v0.2.** The slide maps `cFruit` to
   Crop / — / gap and lists Biomass under "What CGO has no word for". v0.2 maps `cFruit`
   to `Fruit` + `Biomass`, direct. One of the two needs an update.
5. **FoI2 proposal: `Canopy` on `rParGhSun`.** The channel is the solar PAR above the canopy.
   FoI1 `GreenhouseAir` says where it is observed, FoI2 `Canopy` says what receives it. v1.0
   uses `Canopy` the same way on `uIntLamp` (interlights hang inside the canopy). In the yield
   task `cBuf` and `tCanSum` carry `Canopy` as FoI1, and PAR drives the assimilation that
   fills the buffer. Effect (RDF2Vec, `sum`, three embedding seeds): `rParGhSun` ~ `uIntLamp`
   0.64 → 0.76, `rParGhSun` ~ `co2Air` 0.80 → 0.76, `rParGhSun` ~ `iGlob` 0.78 → 0.74. Nothing
   else moves.

   `Water` on `vpAir` and `vpOut` was the first FoI2 proposal and is dropped. CGO has no
   water-vapour class. Its `Water` is a bare subclass of `Source`, next to `Ground`, `Light`,
   `Air` and `CO2`, and bare siblings get near-identical vectors (`Water` ~ `Ground` 0.98,
   `Water` ~ `Light` 0.98). `Water` therefore moved `vpAir` toward `tSoOut` (+0.16) and
   `iGlob` (+0.10) as much as toward `vpOut` (+0.11), and lowered the relation check of note 8
   for `vpAir` from 0.79 to 0.71. The same geometry gives v1.0 a side effect that stays:
   `Sunlight` (`iGlob`) and `Ground` (`tSoOut`) are near-identical (0.96), so `iGlob` ~
   `tSoOut` rises from 0.73 to 0.86. `Site` instead of `Ground` lowers it to 0.79 but raises
   `tSoOut` ~ `hElevation` from 0.62 to 0.74, and `Ground` is the more precise term, so it
   stays.
6. **Actuator proposal: a fourth role.** In SOSA an actuator acts on a property of a feature
   of interest. The role names the device that controls the channel's quantity. For the four
   state channels the device is the same CGO class as the FoI1 of the channel that records the
   device's state, so the control loop appears as a shared concept. The pipe temperature gets
   the boiler, the device that sets it.

   | Channel | Actuator | Shared with | Loop in GreenLight |
   |---|---|---|---|
   | `tAir` | `HeatingPipe` | FoI1 of `tPipe` | the pipe rail heats the air |
   | `vpAir` | `VentilationWindow` | FoI1 of `uRoof` | roof ventilation removes vapour |
   | `co2Air` | `CO2EnrichmentSystem` | FoI1 of `uExtCo2` | CO2 dosing |
   | `rParGhSun` | `ShadeScreen` | FoI1 of `uShScr` | the shading screen cuts incoming sunlight |
   | `tPipe`, `tGroPipe` | `Boiler` | — | the boiler sets the pipe temperature |

   The role holds one concept, so a channel gets the device whose control purpose is that
   quantity. Ventilation also acts on `tAir` and `co2Air`, but heating and CO2 dosing are
   their dedicated devices. The weather channels, `hElevation` and the day switches get no
   actuator. The controls get none either, because their FoI1 already names the device.

   `Boiler` is one of the few CGO classes with structure of its own: restrictions for the
   economiser, the flue-gas condenser, the risk class and the hot-water type, and
   `BoilerPart partOf Boiler`. `CentralHeatingSystem hasPart HeatingPipe` ties it to the pipe
   (`Boiler` ~ `HeatingPipe` 0.69). On `tPipe` it lowers `tAir` ~ `tPipe` from 0.91 to 0.88
   and the pairs above 0.9 from 10.3 to 9.3, and leaves the loop intact (note 8).

   **Code.** `Actuator` is the fourth role in `src/data/components/mapping.py` (`ROLES`,
   `ROLE_KEYS`). `n_roles` follows `len(ROLES)`, so v0.1 and v1.0 read with an empty slot.
7. **Prop correction: `rParGhSun` `Radiation` → `PAR`.** CGO defines `PAR` as the 400–700 nm
   band of solar radiation that photosynthetic organisms use. The channel is the solar PAR
   above the canopy, so `PAR` is a direct match where `Radiation` was approximate. The global
   geometry does not change (note 8). `Radiation` is also a subclass of `WeatherCircumstance`,
   so the correction moves `rParGhSun` a little away from the weather block (`rParGhSun` ~
   `iGlob` 0.78 → 0.75).
8. **Checks of the v1.1 proposal.** Each row is v1.0 plus the named changes. The checks use
   the forecast channels and the `sum` composition without centring.
   Phase 2 then uses the chosen mapping in its own cells. The arms:
   - RDF2Vec: `grid-imports-base`, three embedding seeds,
   - OWL2Vec\*: `cgo-v2.4`,
   - CGO / both: the RDF2Vec and OWL2Vec\* priors side by side, each scaled to unit
     length,
   - random: ten table seeds.

   *Relation AUC*: for each target, how often its direct GreenLight neighbours have a higher
   prior cosine than the other channels. 0.5 is chance. The neighbours were written down
   before scoring: `tAir`: `tOut`, `tPipe`, `uRoof`. `vpAir`: `vpOut`, `uRoof`. `co2Air`:
   `co2Out`, `uExtCo2`, `uRoof`.

   | Mapping | RDF2Vec | OWL2Vec\* | CGO / both | random |
   |---|---|---|---|---|
   | v1.0 | 0.41 | 0.40 | 0.40 | 0.64 |
   | + Actuator on the four state channels | 0.64 | 0.65 | 0.68 | 0.83 |
   | v1.1 proposal (notes 5–7) | 0.64 | 0.65 | 0.68 | 0.84 |

   *Nearest other channel*: per target, the highest cosine to any other channel, averaged
   over the three targets. Lower means the targets stand out more. *Pairs above 0.9*: the
   number of channel pairs whose priors are nearly the same. *Rank*: the effective rank of
   the 20 priors.

   | Mapping | Nearest, RDF2Vec | Nearest, CGO / both | Pairs above 0.9, RDF2Vec | Pairs above 0.9, CGO / both | Rank, RDF2Vec | Rank, CGO / both | Rank, random |
   |---|---|---|---|---|---|---|---|
   | v1.0 | 0.95 | 0.95 | 14.3 | 15 | 7.6 | 7.6 | 14.5 |
   | + Actuator on the four state channels | 0.88 | 0.89 | 10.3 | 10 | 7.5 | 7.4 | 14.4 |
   | v1.1 proposal (notes 5–7) | 0.88 | 0.89 | 9.3 | 9.3 | 7.7 | 7.6 | 15.0 |

   Reading:
   1. The Actuator carries the relation check: 0.41 → 0.64 on RDF2Vec, the same step in
      every CGO arm. Per target on RDF2Vec: `tAir` 0.56, `vpAir` 0.79, `co2Air` 0.58.
   2. Notes 5–7 add on top of it: one fewer pair above 0.9, rank +0.2, the relation check
      unchanged.
   3. Three facts of the ontology shaped the choices. Most CGO classes are bare, a type and
      one `subClassOf`, and RDF2Vec cannot separate bare siblings (`Water` ~ `Ground` 0.98,
      `Position` ~ `Status` 0.98). The proposal prefers classes with structure
      (`VentilationWindow`, `HeatingPipe`, `Boiler`) and keeps bare siblings off channels that
      must differ. `GreenhouseAir` is not a subclass of `Air` (cosine 0.42), so indoor–outdoor
      pairs are linked through the Prop only. CGO declares no `sosa:Actuator` subclass and
      marks only `Temperature` as `sosa:ActuatableProperty`, so the Actuator role is our
      extension.

   Tried and rejected, relation AUC on RDF2Vec in brackets (proposal: 0.64):
   - `Water` as FoI2 of `vpAir` and `vpOut` (0.61): note 5.
   - `Air` as FoI2 of `tAir`, `vpAir` and `co2Air`, to state that greenhouse air is air
     (0.54): it ties the three targets to each other and to the whole weather block. Nearest
     other channel 0.88 → 0.92.
   - `Position` as Prop of `uRoof`, a direct CGO match (0.80): the gain comes from the
     property cluster, not from content. `Position` is near-identical to every bare property
     (`AbsoluteHumidity` 0.92, `Status` 0.98), so `uRoof` moves toward every measured
     channel, `tOut` included (0.34 → 0.70). Over the channel pairs the mean cosine rises by
     0.02 and the rank falls by 0.2 in every CGO arm.
   - A Prop on every control, `Position`, `Status` or `Capacity` (0.73): the controls crowd
     (`uRoof` ~ `uShScr` 0.52 → 0.82, rank 7.5 → 6.3).
   - `Site` instead of `Ground` on `tSoOut` (0.65): note 5.

   **Limit: the random arm.** The random arm gets the same shared concepts, with less noise
   between unrelated concepts. Its relation AUC is higher than every CGO arm's, 0.84 against
   0.64. A permutation of the CGO priors, the shuffled arm, scores 0.5 on average, because it
   makes neighbours and other channels exchangeable. The proposal therefore helps the
   CGO − shuffled contrast, not CGO − random. CGO beats random only on relations that the
   mapping does not encode. Example: the light channels (`iGlob`, `rParGhSun`, `uLamp`,
   `uIntLamp`) against the targets score 0.65 on RDF2Vec and 0.62 on CGO / both, against
   0.43 for random.

   **What the checks do not show.** They measure the geometry before training. The relation
   AUC rises partly by construction, because the Actuator adds exactly these loops. The
   checks do not show that the loops improve the forecast. The analysis scripts are not in
   the repository yet.
