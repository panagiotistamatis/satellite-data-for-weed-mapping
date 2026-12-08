# Can satellite data help a drone weed segmentation model?

**Question:** can Sentinel-2 satellite data, used **as an extra input**, improve a deep learning
model that segments crops and weeds in drone imagery?

**Answer, in this study:** no. Satellite data from the wrong date scores the same as the real
data, and every difference stays within the run-to-run spread of the model itself.

![Real satellite data vs controls](figures/fig1_results.png)

> This repository contains the write-up and the results behind the figures.
> The experiment code is not published.

## 1. The question

My thesis model ([repository](https://github.com/panagiotis890/LWViTs-for-weedmapping))
labels every pixel of a multispectral drone image as background, crop or weed. On the
WeedsGalore maize dataset it reaches 83.45% mIoU. It builds on SplitLawin and adds two
modules: ASVF, my own input module that uses NDVI to steer attention towards vegetation, and
Bottleneck-SCSA, the SCSA attention of Si et al. placed at the deepest encoder level.

Drone flights are expensive and capture a single moment. Sentinel-2 images every field on
Earth every few days, for free, with bands that track crop growth. If the satellite could tell
the model something it cannot see in a 1.5 m drone image, such as the growth stage of the
field or the state of the surrounding farmland, that would be a cheap gain.

So the question is simple: does adding Sentinel-2 as an input make the drone model better?

## 2. The scale gap

![One Sentinel-2 pixel vs one drone image](figures/fig2_scale_gap.png)

A drone pixel in WeedsGalore covers about 2.5 mm. A Sentinel-2 pixel covers 10 m. One drone
image (600 x 600 px, about 1.5 m on the ground) is a small square inside a single satellite
pixel, and the whole field is only about 4 x 4 satellite pixels. Whatever the satellite says,
it says it about the field as a whole, never about a single plant.

## 3. Satellite data pipeline

For each of the four drone flights (May 25, May 30, June 6 and June 15, 2023):

1. **Scene search.** Sentinel-2 Level-2A scenes within 4 days of the flight, from a public
   STAC catalogue. Only the small cloud classification layer (SCL) of each candidate is read,
   and the scene with the highest share of clear pixels around the field is kept. Every chosen
   scene is within 3 days of its flight.
2. **Reflectance.** Bands are read as cloud-optimised GeoTIFF windows, reprojected to a common
   10 m grid and converted to surface reflectance. One detail mattered: newer Level-2A
   products store reflectance with an offset, and the catalogue had already removed it for
   these scenes and said so in the metadata. Applying it a second time gave negative
   reflectance for vegetation, so the pipeline now checks that flag.
3. **One vector per date.** 24 numbers: the median of the 10 bands, NDVI and NDRE, computed
   twice. Once over the field itself (40 m window, all clear pixels) and once over the
   vegetation around it (320 m window, pixels that SCL classifies as vegetation).

![Sentinel-2 NDVI of the field over the four flights](figures/fig4_field_ndvi.png)

The signal is real. The field's NDVI stays flat for the first three flights while the young
maize is mostly bare soil, then rises sharply by mid June, while the surrounding vegetation
slowly declines. So the satellite does measure how the season changes.

## 4. Experiment design

**The five runs**

| Run | What the model gets | Role |
|---|---|---|
| `baseline` | nothing extra, same fine-tuning | the reference |
| `onehot-Date` | only the flight date, as a one-hot code | control: does knowing *which day* already explain any gain? |
| `early-F` | the 24 numbers as constant extra input channels (early fusion) | method |
| `asvf-mod` | the 24 numbers shift the channel attention inside ASVF (guided attention) | **main method** |
| `wrong-date` | the same as `asvf-mod`, but with the real vector of a *different* flight date | **control**: does the *content* of the satellite data matter, or only the extra parameters? |

In `asvf-mod` a small MLP turns the 24 numbers into a shift of the ASVF channel attention, so
the satellite can change which spectral features the model emphasises. Its last layer starts
at zero, so at step 0 the model is exactly the original. In `early-F` the new input channels
also start with zero weights.

`wrong-date` uses real Sentinel-2 vectors rather than random numbers, so the values keep a
realistic range and the only thing broken is the match between image and date. Each date
gets the vector of another date, paired to be as different as possible: May 25 with June 15,
and May 30 with June 6.

**Protocol.** Every run starts from the same trained thesis model (83.45% mIoU) and is
fine-tuned for up to 60 epochs with identical settings: same optimiser, learning rate, loss,
batch size, seed and early stopping on validation loss. Only the satellite input changes.
Before training, a check confirmed that every satellite variant produces exactly the same
output as the original model, so any difference at the end comes from what was learned.
Results are on the 26 test images.

## 5. Results

| Run | Test mIoU | Crop IoU | Weed IoU |
|---|---|---|---|
| `baseline` | 82.91 | 74.91 | 75.57 |
| `onehot-Date` | 82.70 | 73.59 | 76.20 |
| `early-F` | 83.26 | 75.26 | 76.21 |
| `asvf-mod` | **83.31** | 74.81 | 76.77 |
| `wrong-date` | **83.34** | 75.64 | 76.12 |

The original thesis model scored 83.45%. The same model, fine-tuned again without any
satellite input, scored 82.91%. That 0.5 point gap is pure training noise, and every result
above falls inside it.

The key comparison is `asvf-mod` against `wrong-date`. If the satellite data carried useful
information, the real vector should beat the vector of the wrong date. It does not: 83.31%
against 83.34%.

All numbers are in [results/results.json](results/results.json).

## 6. Why it does not help

- **Four numbers, not thousands.** There are only four flight dates, so the model sees only
  four different satellite vectors during training. The most it can learn is a small
  adjustment per date, and with this little variety that adjustment fits noise as easily as
  signal.
- **The drone already knows.** Growth stage and canopy cover are plainly visible in a
  multispectral drone image at 2.5 mm, and ASVF already feeds NDVI into the model. A 10 m
  summary of the same field adds little the image does not already show.
- **It matches the literature.** On FLAIR #2, a large benchmark that pairs aerial images with
  Sentinel-2 time series across France, fusing the satellite branch gave only small gains,
  and a pathway very close to this guided attention gained less than its own run-to-run
  spread (Garioud et al., 2023). Lemay et al. (2021) found that conditioning a segmentation
  network on metadata does not help when the network can already infer that information from
  the image.

## 7. A useful finding

![Accuracy and weed share per flight date](figures/fig3_per_date.png)

Splitting the test set by flight date shows where the drone model actually struggles. On
May 25, when weeds cover only 0.3% of the pixels, the model reaches 0.72 mIoU, against 0.84
on June 6. The weakest stage is the earliest one, which is exactly when weed control matters
most for the farmer. That is a better target for future work than adding satellite input.
(June 15 has only 2 test images, so its value is less reliable.)

## 8. Takeaways

- **Controls matter more than the headline number.** Without the `wrong-date` run, "+0.4 points with
  satellite data" would have looked like a result.
- **Two tiers, not one model.** Sentinel-2 is cheap, frequent and covers everything, which
  makes it the right tool to decide *where* to fly. The drone decides *what* is there. Merging
  them inside one segmentation model did not pay off here.
- **Look at the errors, not only the average.** The per-date breakdown says more about the
  model than any of the fusion runs.

## 9. Limitations

- One seed per configuration. The conclusion rests on `wrong-date` matching the real data,
  not on a significance test.
- One field, one season, four dates, 26 test images.
- Only fine-tuning from a trained model was tested, not training from scratch with satellite
  input.
- One satellite summary (a 24 number vector) was tested. A full time series or a spatial
  satellite patch would need a dataset with many fields to be testable.

## Data, credits and license

- **Drone data:** WeedsGalore, Celikkan et al., *WeedsGalore: A Multispectral and
  Multitemporal UAV-based Dataset for Crop and Weed Segmentation in Agricultural Maize
  Fields*, WACV 2025.
- **Satellite data:** contains modified Copernicus Sentinel data 2023.
- **Model:** SplitLawin, from *Weed Mapping in Multispectral Drone Imagery using Lightweight
  Vision Transformers* by its original authors. ASVF is my own module. SCSA is by Si et al.;
  my contribution is its integration at the bottleneck.
- **References:** Garioud et al., *FLAIR #2: textural and temporal information for semantic
  segmentation from multi-source optical imagery*, 2023. Lemay et al., *Benefits of Linear
  Conditioning with Metadata for Image Segmentation*, MIDL 2021.
- **License:** MIT, for the text and figures in this repository.
