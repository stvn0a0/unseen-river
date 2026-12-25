# Shortcut checks

The fine-tuned model (data/runs/tune/dinov2-448-lr1e-05-blocks4-epochs6-seed1), the model that would ship, on 70 practice cameras.

Each score is the median over cameras with its 95% range from resampling river basins. A group of fewer than
5 cameras is marked: its number means little, and so does its range.

## Snow and ice

1530 of 13998 photos are flagged as showing snow or ice (threshold 0).
0 cameras have no close-date score without snowy photos, though with them there is one.
Snow flag checked by eye: 91 of 100 right, which passes.

| Photos | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| all photos | +0.558 [+0.496, +0.589] | 70 | +0.517 [+0.447, +0.552] | 70 |  |
| without snowy photos | +0.581 [+0.519, +0.611] | 70 | +0.537 [+0.466, +0.572] | 70 |  |

## Captions

The model is the same, fitted on painted-over photos. Only what it is shown changes. The two scores should
barely differ.

| Captions | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| painted over | +0.558 [+0.496, +0.589] | 70 | +0.517 [+0.447, +0.552] | 70 |  |
| left in | +0.568 [+0.490, +0.590] | 70 | +0.520 [+0.459, +0.559] | 70 |  |
| left in minus painted over, camera by camera | +0.001 [-0.002, +0.003] | 70 | +0.001 [-0.004, +0.007] | 70 |  |

## Tidal

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| tidal | no score | 0 | no score | 0 | too few cameras to mean much |
| not tidal | +0.558 [+0.496, +0.589] | 70 | +0.517 [+0.447, +0.552] | 70 |  |

## View shift

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| moved | +0.416 [+0.146, +0.517] | 6 | +0.327 [+0.193, +0.346] | 6 |  |
| not moved | +0.585 [+0.499, +0.606] | 60 | +0.529 [+0.474, +0.572] | 60 |  |
| couldn't tell | +0.364 [+0.223, +0.473] | 4 | +0.382 [+0.134, +0.430] | 4 | too few cameras to mean much |

## Level change

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| 1 to 2 ft | +0.518 [+0.515, +0.655] | 17 | +0.510 [+0.472, +0.563] | 17 |  |
| over 2 to 5 ft | +0.591 [+0.431, +0.617] | 29 | +0.552 [+0.352, +0.616] | 29 |  |
| over 5 ft | +0.550 [+0.496, +0.609] | 24 | +0.502 [+0.406, +0.542] | 24 |  |

## Region

| Cameras that are | All pairs | Cameras | Close-date pairs | Cameras | |
|---|---|---|---|---|---|
| Northeast | +0.585 [+0.495, +0.589] | 34 | +0.562 [+0.515, +0.588] | 34 |  |
| Midwest | +0.560 [+0.481, +0.773] | 22 | +0.490 [+0.488, +0.695] | 22 |  |
| South | +0.490 [+0.324, +0.678] | 7 | +0.406 [+0.346, +0.634] | 7 |  |
| West | +0.565 [+0.444, +0.565] | 7 | +0.252 [+0.252, +0.364] | 7 |  |
| other | no score | 0 | no score | 0 | too few cameras to mean much |

A view counts as moved if monthly median photos are shifted by more than 5% of the width for at
least 2 months. "couldn't tell" means too few months, or months too unlike to be matched, so a move
could be hiding there. "not moved" can also hide a move when some months couldn't be compared. Level change is the range of a camera's sampled gauge levels, and an exact 2 or 5 ft
counts in the lower group. Regions are the US Census regions of the camera's state.

## Each camera

Scores are on painted-over photos, all of them.

| Camera | State | Level change | Tidal | View | All pairs | Close-date pairs |
|---|---|---|---|---|---|---|
| CO_Colorado_River_above_Roaring_Fork_River_at_Glenwood_Springs | CO | 3.1 ft | not tidal | not moved | +0.565 | +0.252 |
| CO_Colorado_River_at_Windy_Gap_near_Granby | CO | 1.4 ft | not tidal | not moved | +0.639 | +0.601 |
| CO_Colorado_River_below_Baker_Gulch_nr_Grand_Lake | CO | 1.9 ft | not tidal | moved | +0.431 | +0.133 |
| CO_Colorado_River_near_Cameo | CO | 2.8 ft | not tidal | not moved | +0.326 | +0.031 |
| CO_Roaring_Fork_River_at_Glenwood_Springs | CO | 2.1 ft | not tidal | moved | +0.603 | +0.559 |
| GA_Withlacoochee_River_at_Skipper_Bridge_Road_near_Bemiss | GA | 10.1 ft | not tidal | not moved | +0.678 | +0.634 |
| IL_Illinois_River_at_Florence | IL | 15.9 ft | not tidal | couldn't tell | +0.223 | +0.134 |
| IL_Illinois_River_at_Henry | IL | 9.9 ft | not tidal | not moved | +0.579 | +0.544 |
| IL_Vermilion_River_near_Danville | IL | 21.0 ft | not tidal | not moved | +0.773 | +0.737 |
| IN_WABASH_RIVER_AT_NEW_HARMONY | IN | 16.5 ft | not tidal | not moved | +0.806 | +0.695 |
| IN_White_River_at_Michigan_Street_at_Indianapolis | IN | 11.2 ft | not tidal | not moved | +0.499 | +0.461 |
| LA_Black_River_at_Jonesville | LA | 6.9 ft | not tidal | not moved | +0.551 | +0.406 |
| LA_Red_River_at_Alexandria | LA | 5.5 ft | not tidal | not moved | +0.490 | +0.387 |
| MD_SWAN_CREEK_AT_SWAN_CREEK | MD | 2.0 ft | not tidal | not moved | +0.635 | +0.539 |
| MD_West_Branch_Herring_Run_at_Idlewylde | MD | 2.2 ft | not tidal | not moved | +0.431 | +0.352 |
| MD_Whitemarsh_Run_at_White_Marsh | MD | 3.4 ft | not tidal | not moved | +0.384 | +0.447 |
| NJ_Big_Brook_near_Marlboro | NJ | 2.0 ft | not tidal | not moved | +0.515 | +0.478 |
| NJ_Elizabeth_River_at_Ursino_Lake_at_Elizabeth | NJ | 6.8 ft | not tidal | moved | +0.146 | +0.193 |
| NJ_Hackensack_River_at_New_Milford | NJ | 3.0 ft | not tidal | not moved | +0.099 | +0.118 |
| NJ_Hohokus_Brook_at_HoHoKus | NJ | 1.3 ft | not tidal | not moved | +0.586 | +0.603 |
| NJ_Lawrence_Brook_at_Westons_Mills | NJ | 1.4 ft | not tidal | not moved | +0.016 | +0.069 |
| NJ_Middle_Brook_at_Burnt_Mills | NJ | 2.1 ft | not tidal | not moved | +0.651 | +0.615 |
| NJ_Millstone_River_at_Blackwells_Mills | NJ | 6.2 ft | not tidal | not moved | +0.602 | +0.667 |
| NJ_North_Branch_Raritan_River_near_Raritan | NJ | 4.9 ft | not tidal | not moved | +0.504 | +0.488 |
| NJ_Pascack_Brook_at_Woodcliff_Lake_Outlet_at_Hillsdale | NJ | 1.1 ft | not tidal | not moved | +0.550 | +0.510 |
| NJ_Passaic_River_abv_Beatties_Dam_at_Little_Falls | NJ | 2.0 ft | not tidal | not moved | +0.591 | +0.617 |
| NJ_Passaic_River_near_Chatham | NJ | 2.1 ft | not tidal | not moved | +0.770 | +0.798 |
| NJ_Peckman_River_at_Ozone_Ave_at_Verona | NJ | 3.1 ft | not tidal | not moved | +0.608 | +0.536 |
| NJ_Pequannock_River_at_Macopin_Intake_Dam | NJ | 2.1 ft | not tidal | not moved | +0.585 | +0.572 |
| NJ_Pompton_River_at_Mountain_View | NJ | 4.5 ft | not tidal | not moved | +0.617 | +0.651 |
| NJ_Pompton_River_at_Pompton_Plains | NJ | 3.4 ft | not tidal | not moved | +0.700 | +0.632 |
| NJ_Rahway_River_at_Rahway | NJ | 2.7 ft | not tidal | not moved | +0.678 | +0.671 |
| NJ_Ramapo_River_above_dam_at_Pompton_Lakes | NJ | 1.2 ft | not tidal | not moved | +0.311 | +0.162 |
| NJ_Ramapo_River_at_Dawes_Highway_at_Pompton | NJ | 2.1 ft | not tidal | not moved | +0.461 | +0.402 |
| NJ_Ramapo_River_at_Pompton_Lakes | NJ | 2.4 ft | not tidal | not moved | +0.828 | +0.840 |
| NJ_Ramapo_River_at_West_Oakland_Avenue_at_Oakland | NJ | 3.6 ft | not tidal | not moved | +0.772 | +0.660 |
| NJ_Raritan_River_at_Manville | NJ | 7.9 ft | not tidal | not moved | +0.549 | +0.539 |
| NJ_Rockaway_River_at_Main_Street_at_Boonton | NJ | 1.3 ft | not tidal | not moved | +0.753 | +0.679 |
| NJ_Rockaway_River_at_Warren_Street_at_Dover | NJ | 1.9 ft | not tidal | not moved | +0.824 | +0.822 |
| NJ_Second_River_at_Belleville | NJ | 1.4 ft | not tidal | not moved | +0.343 | +0.160 |
| NJ_Stony_Brook_at_Princeton | NJ | 3.5 ft | not tidal | not moved | +0.749 | +0.731 |
| NJ_Whippany_River_at_Morristown | NJ | 3.7 ft | not tidal | not moved | +0.639 | +0.624 |
| NJ_Whippany_River_near_Morristown | NJ | 3.4 ft | not tidal | not moved | +0.474 | +0.552 |
| NY_Bronx_River_at_NY_Botanical_Garden_at_Bronx | NY | 1.7 ft | not tidal | not moved | +0.474 | +0.513 |
| NY_Carlls_River_at_Babylon | NY | 1.3 ft | not tidal | not moved | +0.382 | +0.387 |
| NY_Chenango_River_at_Oxford | NY | 10.1 ft | not tidal | not moved | +0.737 | +0.726 |
| NY_Titicus_River_below_June_Road_at_Salem_Center | NY | 1.7 ft | not tidal | not moved | +0.699 | +0.610 |
| OK_Lake_Hefner_at_Oklahoma_City | OK | 10.1 ft | not tidal | couldn't tell | +0.324 | +0.346 |
| PA_Codorus_Creek_at_Spring_Grove | PA | 2.1 ft | not tidal | not moved | +0.495 | +0.518 |
| PA_Susquehanna_River_at_Towanda | PA | 8.6 ft | not tidal | not moved | +0.303 | +0.513 |
| PA_West_Branch_Susquehanna_River_at_Lewisburg | PA | 8.8 ft | not tidal | not moved | +0.496 | +0.448 |
| SD_Black_Pipe_Creek_near_Belvidere | SD | 4.4 ft | not tidal | not moved | +0.446 | +0.486 |
| SD_White_River_near_White_River | SD | 7.6 ft | not tidal | not moved | +0.517 | +0.516 |
| UT_Bear_R_Bay_Outflow_at_Causeway_Brg_nr_Warren | UT | 2.4 ft | not tidal | not moved | +0.170 | +0.165 |
| UT_Weber_River_at_Gateway_UTAH | UT | 1.8 ft | not tidal | not moved | +0.719 | +0.563 |
| WI_Big_Eau_Pleine_River_at_Stratford | WI | 10.6 ft | not tidal | not moved | +0.618 | +0.520 |
| WI_Big_Rib_River_at_Rib_Falls | WI | 7.6 ft | not tidal | couldn't tell | +0.404 | +0.419 |
| WI_Big_Roche_A_Cri_Creek_at_HWY_G_near_Leola | WI | 1.8 ft | not tidal | not moved | +0.348 | +0.416 |
| WI_Black_Earth_Creek_near_Park_St_Bridge_at_Black_Earth | WI | 2.1 ft | not tidal | not moved | +0.035 | +0.323 |
| WI_Eau_Claire_River_at_Kelly | WI | 7.2 ft | not tidal | not moved | +0.606 | +0.491 |
| WI_Kickapoo_River_at_HWY_131_at_Ontario | WI | 6.4 ft | not tidal | moved | +0.254 | +0.312 |
| WI_Lemonweir_River_at_New_Lisbon | WI | 9.9 ft | not tidal | not moved | +0.815 | +0.815 |
| WI_Little_Plover_River_near_Plover | WI | 2.3 ft | not tidal | couldn't tell | +0.542 | +0.442 |
| WI_Prairie_River_near_Merrill | WI | 2.3 ft | not tidal | moved | +0.642 | +0.596 |
| WI_South_Branch_Tenmile_Creek_near_Bancroft | WI | 1.4 ft | not tidal | not moved | +0.592 | +0.472 |
| WI_Tenmile_Creek_near_Nekoosa | WI | 1.7 ft | not tidal | not moved | +0.518 | +0.522 |
| WI_Wisconsin_River_at_Muscoda | WI | 8.9 ft | not tidal | not moved | +0.612 | +0.488 |
| WI_Wisconsin_River_at_Rainbow_Lake_nr_Lake_Tomahawk | WI | 4.5 ft | not tidal | not moved | +0.634 | +0.640 |
| WI_Wisconsin_River_at_Wisconsin_Rapids | WI | 10.4 ft | not tidal | moved | +0.401 | +0.343 |
| WI_Yellow_River_at_Babcock | WI | 12.5 ft | not tidal | not moved | +0.656 | +0.556 |
