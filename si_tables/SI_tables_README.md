# Supporting tables deposited with the data and code package

Tables A1-A26 were printed as Tables S1c-S9 in the Supplementary
Information of AGRFORMET-D-26-02361, and A25 was printed again as Table
S8 in an intermediate version of this revision before being withdrawn.
Tables A27 and A28 are new in this revision. They are deposited here,
with the derived tables and the analysis code, so that the Supplementary
Information itself carries only the seven tables needed to follow the
argument (Tables S1-S7). The A numbering does not overlap the S
numbering. The manuscript does not cite the A tables; Text S7 of the
Supplementary Information points to A25 for the full interaction tests,
and the response letter cites A25a and A25b. They are process data,
deposited for traceability only: every number taken from them is stated
in the manuscript, in Tables S1-S7, in Text S7, or in the response letter
itself.

Captions and notes are reproduced verbatim from the Supplementary
Information, with the table numbers updated to the A numbering. Each
CSV holds exactly the cells that were printed: the files were exported
from the built supplementary document, not recomputed, so the values
are identical to those the reviewer has already seen.

| Table | Was | Content | File |
|---|---|---|---|
| A1 | S1c | data coverage and retrieval-quality flags | TableA1a_data_coverage_and_quality_flags.csv, TableA1b_data_coverage_and_quality_flags.csv |

**Table A1 (was Table S1c).** Data coverage and retrieval quality of the phenological metrics in each zone × stage group.

> Coverage is the share of forest pixels for which MCD12Q2 returns a usable greenup and dormancy date. A strict-QA pixel is one whose greenup and dormancy quality flags are both 0. Fill counts pixels replaced from the backup layer; second cycle counts pixels whose date came from the second of two cycles. Median coverage across the 30 groups is 90.0% (range 62.8–100%).

> Quality classes 0–3 follow the MCD12Q2 flag: 0 is best and 3 is worst. Amplitude is the fitted EVI2 seasonal amplitude of the retained cycle, unitless. The amplitude distribution is what the 15% rule of Section 2.1 operates on, so a shallow amplitude means the transition dates are recovered from a weak signal.

---

| A2 | S1d | amplitude-definition sensitivity of the stage contrasts | TableA2_amplitude_definition_sensitivity.csv |

**Table A2 (was Table S1d).** Sensitivity of the stage contrasts to the amplitude definition used to place the transition dates.

> The threshold is the fraction of the seasonal EVI2 amplitude that defines the transition (15% in the paper, 50% and 90% as alternatives). The sample is either each group's own date range or the range common to all groups. Differences are stage minus reference, in days, from the same within-block estimator as Table A10. Interpretation follows Section 5: 'within uncertainty' means the interval lies inside the ±10.7 d retrieval uncertainty of MCD12Q2, 'borderline' means it straddles that bound, and 'interpretable' means it lies outside it. Of the 220 contrasts, 193 are within uncertainty, 12 borderline and 15 interpretable. Relative to the 15% definition, the sign of the median difference changes in 8 of 36 contrasts at 50% and 13 of 37 at 90% when each group uses its own range, and in 11 of 36 and 13 of 36 under the common range. The changes occur in all five stages and in five of the six zones (none in CTZ, 0–5 per zone and definition elsewhere), so they are not confined to the smallest groups.

---

| A3 | S1e | SIF cross-check of the retrieved dates | TableA3_sif_crosscheck.csv |

**Table A3 (was Table S1e).** Cross-check of the MCD12Q2 dates against an independent 8-day solar-induced fluorescence (SIF) series.

> The SIF series is used only as an independent check and never as an input to the stage contrasts. n SIF valid is the number of pixels for which a SIF-based date could be derived. 'EOS beyond window' is the share of pixels whose SIF-based end of season falls outside the retrieval window (DOY 60–292). r and MAE are the correlation and mean absolute difference against MCD12Q2, in days, and are reported only where the comparison is meaningful: both ends of the SIF curve must be resolved inside the window rather than pinned at its edge, because a correlation computed from window-pinned dates is an arithmetic property of the window and not phenological agreement. The screen is passed by 12 of the 30 groups for SOS, 6 for EOS and 4 for both; elsewhere the cells are left as a dash. Where it is passed, spring onset agrees with r = 0.35–0.77 and MAE 9.0–14.8 d, and the SIF end of season is earlier than the EVI2 date by 23.7–25.2 d.

---

| A4 | S1f | terrain and climate range of each group | TableA4_terrain_range_by_group.csv |

**Table A4 (was Table S1f).** Terrain and climate range of each zone × stage group.

> Elevation and slope are summarised over the pixels of each group; the 5th and 95th percentiles show the shared range that the common-support test in Section 5 relies on. LST, precipitation and surface soil moisture are group means of the 3 km fields. TC median is repeated from Table S4 so that the carbon level of each group can be read beside its terrain setting.

---

| A5 | S1g | EVI cross-check of the retrieved dates | TableA5_evi_crosscheck.csv |

**Table A5 (was Table S1g).** Cross-check of the MCD12Q2 dates against an independent EVI-based retrieval.

> The EVI retrieval is an independent implementation of the same 15% amplitude rule on the 16-day MOD13Q1 composite, used only as a check on the 500 m dates. r and MAE are the correlation and mean absolute difference against MCD12Q2, in days, and are shown only where both ends of the EVI curve are resolved inside the retrieval window (the same screen as Table A3); this holds for four groups, all in WTZ. There, GSL agrees weakly (r = 0.02–0.58; MAE 25.4–35.3 d), which is expected given the 16-day compositing period, and the retrieval is not used as validation.

---

| A6 | S1h | carbon, biomass-carbon and NPP contrasts | TableA6a_carbon_and_productivity.csv, TableA6b_carbon_and_productivity.csv |

**Table A6 (was Table S1h).** Carbon stock and modelled productivity of each zone × stage group. (a) Stage medians.

> NPP is MOD17A3HGF, a light-use-efficiency model driven by remotely sensed inputs; it is neither a flux-tower observation nor GPP, and is used only as a falsification test against the carbon-stock ordering. Units are converted from the native 10⁻⁴ kg C m⁻² yr⁻¹. Intervals are from the 50 km block bootstrap. n is the number of pixels with a valid NPP value, which is smaller than the phenological n of Table S2.

> Classes are the low, intermediate and high terciles of the phenological metric within each zone × stage group, as in Table A26. NPP columns are g C m⁻² yr⁻¹; ΔTC and ΔBIO are Mg C ha⁻¹. ΔBIO is the contrast in live biomass carbon (AGBC + BGBC) between the same two classes, from the same block bootstrap. Same direction is yes when ΔNPP and ΔTC share a sign. The last column is the absolute biomass contrast as a percentage of the absolute TC contrast. In 12 of the 18 rows this is below 12%, and ΔBIO and ΔTC have opposite signs in 10. MOD17A3HGF is a model estimate, not a flux observation and not GPP.

---

| A7 | S1i | GMM versus GAM fits of the pooled distributions | TableA7_gmm_vs_gam.csv |

**Table A7 (was Table S1i).** Comparison of a generalised additive model and a Gaussian mixture model fitted to the pooled stage distributions.

> Both models are fitted to the pooled per-pixel distribution of the metric across all stages of a zone, and are compared on the amplitude-weighted moments of the fitted density. The comparison is reported as a quality-control check on the stage classification: the two fits differ at the level of the fitted moments but neither enters the per-pixel phenology analysed in the paper. The comparison was run for the STZ only, over its five stand-age levels, as in the original quality-control check. Information criteria are not comparable between the two families and are therefore not tabulated.

---

| A8 | S2b | missing values and the sample after each filter | TableA8a_missing_values_and_sample.csv, TableA8b_missing_values_and_sample.csv |

**Table A8 (was Table S2b).** Missing values by variable and the sample at each stage of filtering. (a) Sentinel values per zone and variable.

> Sentinel values (−9999) are converted to missing. Percentages are of the raw pixels of the zone. The loss is concentrated in TZ (14.15% of raw pixels) and, among variables, in the radiation field (SSR, up to 10.74% of a zone's pixels) and in the atmospheric-demand fields (EDDI, SC-PDSI and VPD, up to 5.48%); the remaining predictors carry sentinels in fewer than 1% of pixels.

> n raw is the number of 3 km cells of the zone. 'Any sentinel' counts cells with at least one sentinel predictor. 'After QA' applies the forest-cover and phenology quality filters. The last five columns give the sample of the random-forest models, after pixels with an incomplete predictor vector are dropped; the three metrics differ because a pixel may lack one date and not the others.

---

| A9 | S3 | random-forest performance of every fitted model | TableA9_rf_model_performance.csv |

**Table A9 (was Table S3).** Random-forest performance of each retained zone × stage × metric model.

> R² random is a single 80/20 random split (random_state = 42) and is shown only for comparison; R² spatial is the pooled out-of-fold value from 10-fold GroupKFold on 50 km blocks and is the criterion used in the paper. ΔR² = R² random − R² spatial. Moran's I is computed on the out-of-fold residuals with an eight-nearest-neighbour, row-standardised graph. No out-of-bag error and no cross-validated hyperparameter search were used. Six of the 90 zone × stage × metric combinations were not fitted because fewer than 30 pixels remained after the quality filter; 63 of the 84 fitted models met R² spatial ≥ 0.45 and are the ones interpreted in the paper.

---

| A10 | S4 | block-level stage contrasts with 95% intervals | TableA10_block_stage_contrasts.csv |

**Table A10 (was Table S4).** Stage contrasts in the phenological metrics, estimated within 50 km blocks.

> Differences are the median within-block difference (stage minus reference, days) across blocks, with a 2.5th–97.5th percentile interval from 1,000 block-bootstrap replicates; the HL shift is the cross-block Hodges–Lehmann shift. n ref and n stage are pixel counts on each side, not the number of paired pixels; Blocks is the number of 50 km blocks holding at least five pixels on both sides. CTZ and TZ contribute three contrasts per metric instead of eight because the young class there is too small to form blocks. 114 contrasts are listed.

---

| A11 | S4b | robustness to the definition of the over-mature class | TableA11a_overmature_definition_robustness.csv, TableA11b_overmature_definition_robustness.csv |

**Table A11 (was Table S4b).** Robustness of the stage contrasts to the definition of the over-mature class.

> Three alternative rules were applied to the same 114 contrasts: B_quantile re-divides the age classes at area quantiles, and C_x0.8 and C_x1.2 scale the age thresholds by 0.8 and 1.2. Sign preserved counts contrasts whose median difference keeps its sign; significance preserved counts contrasts whose 95% interval excludes zero under both definitions; Max |Δ| is the largest change in the median difference. A further rule (stratification by forest origin) was not applied, because the available land-cover layer covers only 9–38% of the analysed domain and is absent north of 52°N, so a within-origin estimate would confound stage with coverage.

> 66 of the 342 rule × contrast combinations change sign. They are listed so that no sign claim in the paper rests on them.

---

| A12 | S4c | sensitivity to dropping coarse covariates and thinning pixels | TableA12_coarse_covariate_sensitivity.csv |

**Table A12 (was Table S4c).** Sensitivity of the random-forest ranking to dropping the coarse covariates and to thinning the pixel sample.

> FULL uses all 12 predictors on the complete pixel sample; SA drops CO₂ and solar radiation, whose effective support is far coarser than 3 km; SB01 and SB05 keep one pixel per 0.1° and per 0.5° cell, which removes the pseudoreplication induced by the coarse fields. Top-1 unchanged counts models whose leading predictor is the same as under FULL; the mean top-5 overlap is the number of predictors shared with the FULL top five.

---

| A13 | S5a | attribution shares and leading predictors | TableA13_attribution_shares.csv |

**Table A13 (was Table S5a).** Attribution of all 84 fitted models: group shares and the five leading predictors.

> Shares are percentages of the summed mean |SHAP| of the model and sum to 100 across climate (seven predictors), geographic position (longitude and latitude) and terrain (elevation, slope and aspect); R² spatial is repeated from Table A9. The 84 models are the 63 with R² spatial ≥ 0.45 and the 21 flagged as low reliability in Table A9, and all 84 enter the group averages quoted in Section 3.3 of the main text. Explained is the number of sampled pixels used by the explainer. The leading predictors are listed in descending order of mean |SHAP|. Per-predictor mean |SHAP|, ΔSHAP with its bootstrap interval, Spearman ρ and sign consistency for all 12 predictors are provided as a Supplementary Data file.

---

| A14 | S5b | variance inflation factors and collinear pairs | TableA14a_vif_and_collinearity.csv, TableA14b_vif_and_collinearity.csv |

**Table A14 (was Table S5b).** Variance inflation factors of the 12 predictors by zone.

> VIF is computed from the inverse of the Spearman correlation matrix of the complete-case pixels of each zone (CTZ 21,048; PZ 32,776; MTZ 107,900; WTZ 65,447; STZ 132,666; TZ 10,052). Three values exceed 10 (longitude in CTZ 19.70, elevation in WTZ 11.44, latitude in MTZ 10.29) and 27 of 72 exceed 5; the grouped attribution (Table A13) and the models without coordinates (Table A15) are reported for this reason. The pairs with |Spearman ρ| > 0.7 are listed in the following block.

> Twenty-two pairs exceed the threshold. Only pairs above the threshold are listed, so a zone absent from this block has none (STZ). A single correlation coefficient is not a VIF; the collinearity that matters for the models is quantified in the preceding block.

---

| A15 | S5c | models with and without the geographic coordinates | TableA15_m0_to_m3_models.csv |

**Table A15 (was Table S5c).** Models with and without the geographic coordinates.

> M0 uses all 12 predictors; M1 removes longitude and latitude; M2 uses only longitude and latitude; M3 removes longitude, latitude and elevation. All four are fitted independently with the same blocked protocol, and each dR2 is the difference from M0 on the same pixels. The models are not nested reductions of one another, so dR2 is not a variance partition. Median R² is 0.609 (M0), 0.578 (M1), 0.435 (M2) and 0.545 (M3); the median M2/M0 ratio is 0.743, that is, coordinates alone retain most of the explanatory power. Group shares for M0 and M1 are shown in Fig. S25.

---

| A16 | S6a | carbon and moisture metadata | TableA16_carbon_metadata.csv |

**Table A16 (was Table S6a).** Reference period, native support and processing of the carbon and moisture fields.

> 1 Mg C ha⁻¹ = 1 tC ha⁻¹. SOC is the sum over six standard depths of SOCi × BDi × Di/100, where BD is bulk density and D is layer thickness; coarse fragments were not corrected. SoilGrids provides product-level quantiles that were not propagated pixel by pixel, so the p5–p95 values in Table S4 are spatial percentiles rather than uncertainty intervals.

---

| A17 | S6b | variance decomposition of total carbon | TableA17_variance_decomposition.csv |

**Table A17 (was Table S6b).** Decomposition of the variance of total carbon.

> Var(TC) = Cov(TC, SOC) + Cov(TC, AGBC) + Cov(TC, BGBC), so the three shares sum to 100 by construction; the decomposition is an identity, not a fitted model.

---

| A18 | S6c | decomposition of the stage differences | TableA18_stage_difference_decomposition.csv |

**Table A18 (was Table S6c).** Decomposition of the carbon difference between forest stages.

> Differences are stage minus reference in Mg C ha⁻¹; the percentage columns give each component's share of ΔTC. Shares can leave the 0–100% range when a component moves against ΔTC. |ΔTC| is at least 4.9 Mg C ha⁻¹ in all 12 contrasts, so the shares are interpreted; where ΔTC is small the shares would be unstable and are not used.

---

| A19 | S6d | day-of-year closure of the phenological metrics | TableA19_day_of_year_closure.csv |

**Table A19 (was Table S6d).** Internal closure of the phenological metrics.

> SOS = green-up + 80, EOS = dormancy + 266 and GSL = dormancy − green-up + 186 as delivered by MCD12Q2, so GSL is algebraically EOS − SOS. Rebuilding GSL from the raw cycle layers and from the converted dates agrees with the reported GSL to within 0.0011 d in every zone × stage group.

---

| A20 | S7a | sample support and moisture range of each stage curve | TableA20_stage_curve_support.csv |

**Table A20 (was Table S7a).** Sample support and moisture range of each stage curve.

> Moisture (SSM) is in m³ m⁻³. n is the number of pixels in the group and n fitted the number entering the LOWESS fit (a 50 km block sample capped at 5,000 pixels); Blocks is the number of 50 km blocks. Common low/high is the intersection of the stage-level 2nd–98th percentile ranges within the zone. Flagged marks groups below 100 pixels, which are not interpreted (CTZ, PZ and TZ young). edge_frac is the proportion of bootstrap replicates whose maximum falls in the outer 10% of the common range; 20 of the 28 fitted cells exceed 0.2. All fits use span 0.6, three robustness iterations, 200 bootstrap replicates and 200 moisture bins.

---

| A21 | S7b | sample support of the phenology-class cells | TableA21_class_curve_support.csv |

**Table A21 (was Table S7b).** Support of the phenology-class cells used in the class contrasts.

> Each zone × stage × metric is split into a low, an intermediate and a high class by the mean ± 1σ rule. n is the number of pixels in the cell, the moisture columns are in m³ m⁻³, and median bin count is the median number of pixels in the 20 equal-width moisture bins of the common range. Flagged cells have fewer than 100 pixels (35 of 252).

---

| A22 | S8a | properties of the stage curves | TableA22_stage_curve_properties.csv |

**Table A22 (was Table S8a).** Properties of the stage curves over the common moisture range.

> H is the mean fitted total carbon over the common range (Mg C ha⁻¹); S is the mean first derivative over that range (Mg C ha⁻¹ per unit m³ m⁻³, and may be negative); P is the moisture at which the fitted curve peaks (m³ m⁻³). Intervals are 2.5th–97.5th percentiles from 200 block-bootstrap replicates over 50 km blocks. edge_frac is the proportion of replicates whose peak lies in the outer 10% of the range; values above 0.2 mean that no interior peak is resolved, which is the case for 20 of the 28 cells. Flagged marks the PZ young group (n = 58). Category-level H, S and P are provided as a Supplementary Data file.

---

| A23 | S8b | class contrasts and curve crossings | TableA23_class_contrasts_and_crossings.csv |

**Table A23 (was Table S8b).** Which phenology class sits highest on the carbon–moisture curve.

> H values are in Mg C ha⁻¹. The highest-class column names the class with the highest curve (high, low, intermediate) or indistinguishable where the bootstrap intervals overlap. Across the 36 entries the classes are indistinguishable in 24, the low class is highest in 7, the high class in 4 and the intermediate class in 1, which is why the paper reports ordering rather than a single optimum. Pairwise ΔH and crossing positions are provided as a Supplementary Data file.

---

| A24 | S8c | curve height before and after adjustment | TableA24_curve_height_adjustment.csv |

**Table A24 (was Table S8c).** Curve height before and after adjustment for covariates.

> ΔH = H adjusted − H raw in Mg C ha⁻¹, with a 50 km block-bootstrap interval; ΔH ranges from −71 to +112 Mg C ha⁻¹ across the 26 groups. The adjustment includes climate, terrain and forest origin. Species composition is not included, because no wall-to-wall species map is available, and this remains a limitation of the adjusted values.

---

| A25 | S8d, then S8 | stage x moisture interaction | TableA25a_stage_moisture_interaction.csv, TableA25b_stage_moisture_interaction.csv |

**Table A25 (was Table S8d, printed as Table S8 in the revised Supplementary Information and withdrawn from it in the final version).** Test of a stage × moisture interaction in the carbon–moisture relationship.

> Each row is one joint test: an additive and an interaction model are fitted to the same pixels of a zone and carbon component, treating forest stage as a factor with five levels. F, p and ΔAIC therefore describe the whole stage × moisture term and are shared by the five stages of that zone and component; ΔAIC is the interaction minus the additive value, so negative values favour the interaction. ΔR² is the difference in explained variance (range 0.001–0.051, largest in TZ at 0.051). The stage-specific slopes are given in the continued block.

> Values are the percentage change in fitted carbon for a 0.05 m³ m⁻³ step in moisture, with a block-bootstrap interval. A positive value means the stage curve rises with moisture. Two CTZ young intervals are too wide to be informative and are shown as a dash.

> The table was printed as Table S8 in an intermediate version of this revision and then withdrawn, so it appears only here; the two CSV files listed above remain the source values.

---

| A26 | S9 | sensitivity of the class ordering to the classification rule | TableA26_threshold_sensitivity.csv |

**Table A26 (was Table S9).** Sensitivity of the phenology-class ordering to the classification rule.

> The first six columns give the class with the highest mean total carbon under each rule (low, intermediate, high); the last three columns summarise stability. The highest class is identical under all six rules in 52 of the 70 zone × stage × metric combinations (74.3%), and the rank correlation with the k = 1 rule stays at or above 0.9 in 41 of 70 (58.6%). Category ordering is therefore reported as threshold-sensitive rather than robust. Twenty-four of the 28 groups appear, because groups without a k = 1 result are omitted. A dash means the rule could not be applied to that group, because one of its three classes then held fewer than 100 pixels.

---

| A27 | new in this revision | retention of stage contrasts after origin and terrain adjustment and age-map perturbation | TableA27_stage_contrast_adjustment.csv |

**Table A27 (new in this revision).** Retention of stage contrasts after adjustment for stand origin and terrain, and after age-map uncertainty.

> Material contrasts are those in which the unadjusted difference was at least 2 d and its 95% interval excluded zero. Smaller contrasts carry no claim in the manuscript and are excluded from the denominator. Gate 2 retains a contrast where the attenuation was at most 30%, the sign did not flip and the adjusted interval excluded zero. Gate 3 additionally requires that neither boundary band changed the sign and that the 5th-95th percentile interval of 100 age-perturbation replicates excluded zero. Origin-valid pixels are those used in the joint model; the planted fraction is missing elsewhere. The rank correlation is between stage and planted fraction within each zone, and all six values are below the collinearity threshold of 0.7. Twenty of 41 material contrasts pass Gate 2 and 17 pass both gates. By zone the pooled retention ranges from 0 of 10 in the WTZ to 7 of 8 in the MTZ, so retention is reported per zone rather than as a claim common to all zones.

---

| A28 | new in this revision | stage contrasts on the forest-type-labelled subset, with and without terrain and forest type | TableA28_forest_type_subset.csv |

**Table A28 (new in this revision).** Stage contrasts on the subset of analysis pixels that carry a land-cover label, decomposed into the effect of the subset itself, of terrain, and of forest type.

> Contrasts are for each stage relative to mature stands, evaluated at the median covariates of the labelled subset, with standard errors clustered on the 50 km blocks. Delta full sample repeats the unadjusted contrast on all analysis pixels. Delta labelled subset restricts the same model to pixels with a forest-type label. The two models that follow add cubic B-splines of elevation and slope (five basis functions each) with sine and cosine terms of aspect, then the dominant land-cover type as a categorical factor. Attenuation is the change in the contrast between consecutive models divided by the preceding value, so the three attenuation columns are sequential and the fourth is the total against the full sample. A blank forest-type column marks a contrast where the stage or the mature reference held fewer than 100 labelled pixels, so the ratio is unstable; 39 of the 48 material contrasts are estimable. The denominator of 48 is the rule of Table A27 applied to the full sample; Table A27 applies it to the origin-valid subsample and obtains 41. The two sets overlap in 34 contrasts and are not nested, because the same difference can exceed 2 d in one sample and not in the other. The types retained by zone are DBF, MF, DNF and ENF in the MTZ; DBF, MF and ENF in the WTZ; MF, EBF, DBF and ENF in the STZ; EBF and MF in the TZ; and MF, ENF and DBF in the PZ. Types with fewer than 100 labelled pixels were dropped: DNF in the WTZ (36), STZ (3) and PZ (1), DBF and ENF in the TZ (29 and 6). The CTZ has four material contrasts, of which two are estimable; its half-mature class holds 11 labelled pixels. For the overmature-minus-mature comparison the forest-type step changes the contrast by at most 1.3 d in the MTZ, WTZ, STZ and TZ and never changes its sign, but it removes the SOS contrast in the PZ (+3.3 d to 0.0 d). The labelled subset is not representative of the full sample: its overmature-minus-mature contrasts already differ from the full-sample values by 0.4 to 15.5 d, so the subset result is a sensitivity check and not an alternative estimate.
