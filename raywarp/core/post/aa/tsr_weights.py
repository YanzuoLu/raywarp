"""Embedded Apache-2.0 FP16 weights (`2,384 B`, 1,192 params) for Neural TSR (`v2`, half-LR).

Trained strictly from scratch on 7 disjoint physical regimes (moving lights & light switches on
static geometry, sharp procedural micro-bars/wires/mirrors, exposure shifts, glossy interiors)
with zero overlap with held-out OOD benchmarks (zero external pretrained weights; Apache-2.0).

Strictly unseen OOD stress-test summary vs `v0` analytic TSR (`11/11` domains passed, `0` NaNs):
- Dense forest cutout foliage (`0.5x` / `0.67x`): `VAL_SCORE -15.8% / -14.7%`, `+1.57 / +1.49 dB`
- Outdoor cafe & foliage (`0.5x`): `VAL_SCORE -24.3%`, `+1.78 dB` PSNR, `+4.24 dB` tPSNR
- 24-material glass/SSS/metal workshop (`0.5x`): `VAL_SCORE -13.1%`, `+1.01 dB`, `+4.25 dB` tPSNR
- Night 216-light high-contrast hall (`0.5x`): `VAL_SCORE -8.3%`, `+1.34 dB` PSNR
- 16-frame animated micro-text/wires/blinds (`0.5x` / `0.67x`): `VAL_SCORE -13.7% / -11.7%`
- 2M-tri dense sub-pixel CAD (`0.5x`): `VAL_SCORE -10.3%`, `+0.58 dB`, `+4.30 dB` tPSNR
- Non-pinhole Double-Sphere ~155 deg fisheye (`0.5x`): `VAL_SCORE -15.8%`, `+1.37 dB`
- Moving light on static geom (zero MVs, `0.5x`): `VAL_SCORE -1.0%`, `+0.47 dB`, `+3.99 dB` tPSNR
- 4-world `512^2 -> 1024^2` partial RL reset: `VAL_SCORE -16.4%`, `+1.40 dB`, `0.0` unreset diff
- PyTorch <-> NVIDIA Warp FP16 parity: `srgb_l1 = 0.001751` (gate `< 0.005`), `0` NaNs
"""

from __future__ import annotations

import base64
from typing import Final

import numpy as np

# Raw little-endian IEEE-754 float16 payload: w1(32,28) | b1(32,) | w2(8,32) | b2(8,) = 2,384 B.
_V2_HALF_LR_FP16_B64: Final = (
  "4q9cqwMp2C8IML2wgrGsrjixhzABs06uqKzarZqQfKXzIiooLKxEsiuydqsxrXSyaqiLLVOuCaCDrJOsjgmXMLIu"
  "xqtmrs2wl7EPMHOxmK0vrxKuKK20sOIsDy8OsN+rO7AnspqvALDbMXwumK4ysUUozaCCKGO2LrRnMuUkli9qMAm0"
  "nqMKLgwsOa8cJqCwRDDWrSUhQTFKMlYyOzLxMr+vIicPL/MoL64BsOEuji9MLP4oA7JhrQmzgTJYr5uxdK5Qr6ur"
  "aLG6K78tf6esqTewbK9Nq5mtdC9gJ3mxCrJ0rTGsNSdVLlIvBq00qpewrq0gLRSuM63dKxKxNKuBMqEizSdVrVWy"
  "GLSDr/2yFrQaL1yvX6P+rUmpDSeVL2G1LraEMlivNZRdMMCwECIoKZsmQCFwqqCziy4cLtounjTjMCczLzNONMWs"
  "faz/qUowQypGIyIsYLOBstEswjG6Lwwu9bIlMn0wq57irScnuSyqLaeu7KSFK4mnwDEtMWUwOLV8LtwvpyxBskew"
  "iC4VMFamBKmksv6u6bO/MiSyvK0+pL+riaoNsusqCSixsd8jQ7G0pu6tfKybMfEp668RrKgwCzBUDiezD7HDK3Yx"
  "PjJ+Mi6wCSrIMRItzyuxMG0ysStVsLgreyRMHkIymTBGLTSyGi14p9gtVzGPLl+sUKuqrrQvTTHkM/IsvLDmMwUx"
  "lCxZrSYx3jS5rt2tNCmtINUtAS1HMJcvqLRcqiUxHjI5r56s8S6rtbS0nzRosNiuRiZMspSyVS9prYKySLAztXgz"
  "Bq9wrKgwwzA3MqotsyoTsPUwjqg3sUipOKZ/rBU0vjV0szorzZydrvwwaqzyqsgwlaOfLC822qeSnfSlqbM8sxey"
  "8K8Bs50warArLh+trC5RJwssYLUHs1UxHKSVGdcwXrRToHsr6a3TqK4mxKqYMBuyop5+MfkxoDQqMhsxWbFyJqEq"
  "8ygQsVCz6qpeMaQzvbGwqEaylbKqLQqy7K/IsDmte6zVJY0rbyfDsI2uILDxssKvcKz2LSYexKz/pv8sWik3LImy"
  "ibJpLSYs8zJdMD2xai0LMgosSCiHLwswUR23sKwoAyxmLKEv2S8UMB6z7xiSLckvwbBPrFGpNDEwKFGrybAssCey"
  "GzDJsQOtUaipoDWriK+/paUv36EPJeyoWKsgsTKyIzHyqdKuIq95sHisCSyjMB4o0K0/rImlR7DRLzKwj6sKKRus"
  "pa/BsdEgEajHsLGmgK2VsCmxrbB6Mcwp6LC1sZ2sWifgMC238LcjNI8syy77MVe0Xx/WpPGsYK6KKcC2mTIfpUIn"
  "VDQINLQyGTNlMwW0Tyi/rNco2DGIMOqGCLG3rWQp/zPAM7wwG7AqM8gzdo/hopUzyzTiIhirQiNnqhUnWTLOMIgt"
  "G7YEJBcyVTFmK2qdli8ctLqzVDGiH8YvITI1s5IZuC+opA2ozSgKsFcv7CPpHAkvtTScL3IySDNcshSJgSoEJhgt"
  "cTIoraAp6ileLe0yGS3gMbyqMDDdMAQlAx+QMFE0MavorKsyaikkpkswYiofL6GroyZULlwvFLFgoi4mIS8lK1wq"
  "Pq6Ts+ewLDHTsCixlyJysOut0rTaknMsd6j8rcarZ6VUsgGwjDMKKjmzybL0sOChAC0BL/Mt96zpqNqtfLEWKt+x"
  "mKvnFQaqTK3ysu4igymfsB+s46/WsBev16V1MtagqbB5rA6qP6Q7MNa0YLXKMQyoaCoIMAuvqTD2LIyLH6mXp1e0"
  "jy/YqL4o8C8rMCky4C9lNK8tzaidKJUvuDMfMYayTDOoLTmudTFhLZswcq6ZNO0uozWANIEknTZSsXKoEDVFMVsu"
  "uic5rLwsTDEhsDQsCTPCKUQtB7NANDc3hLSUMLYe6SoIMJQmrihyFtKlODC0Ng6tp7CpmwO2e7Exs0C0HbF/qpaq"
  "QDGDLOyx1qzRLDUwvizWosqqybBWrqgwELBYsA4dUBows/iw1qiHLlKxr6xMsZCxAawVs2EwADBEs6evHjREMNUn"
  "x6hILresqTK2MgUu2qqKMlU0TS+2Kc8xcDNGKPCkhywsrb8muCy5MD4whrQxpsgxNzEjMBAuAiP0rKWw/SXkLlQw"
  "hi88sPcuLDHwKs+lJCooLzcmMK4XLNEuHSOoLQcwOzK3r0IoHiqPL6agYKtrrbovZienIwyxL5tprxMx8a7Tot2o"
  "JpkZongtmKzuKC2uA7KDsn2xn7LSsWktPiydqYGvIrD8srOmzS00MF6tcLLOsA6zZiysr1eqf6p8sA6hoyyupeQp"
  "dbKnrPCuS7GvsTeviyiiJbylAK4usO2rtCX5L14qJqveroivTbK0LnuyjLCWoVGqSqx6sbspTysosCOvkK3urgOr"
  "d66KLCEsuKx8squw668qMO+v766wMAowt68SMHwwciMZrQcw8LAyMI2vqa/cMDswCzBQMHWv5a+dMC0xPqewr4Yw"
  "JjDCrrCwqbBjs4mytTKlspey1DK+Mm2yhTIgM/gstbKgMsWzEzObsmCyTzOcMp8yXTJ9srmy1jL+M5uyV7LAMr0y"
  "YbLqsv+yOaRGJWqoYiRcIsocEaqpJN2mq6YFsP8cJKkTpCOnGibJJvio66pDqCGPUSbvJNYZsi3IpOAlS6iMojAk"
  "D54roWEx1zDJsbUwmDFEspGxizB/sTeyzajhMHyxJzEcstIw6jBbsmex2bEdsoUwtjFosuaxAjF4MHyyBbKUMI0x"
  "STFosB+vky+Irwiw6i+KLwiv4C+XLxYhebCNL22w9S+Ar+yudTDmLmYvAC8przmvGzAHMSqwtq4+L8ovQa8QsBmw"
  "CLC8rscu465gr9Evri6hroYuTy/bJMevuC49sPMuxa6ZrosvjS6/LpMusa6krtovLi/Jr26uqC4OL3yuja+Sr2qw"
  "obCwMHiwzbCkMMYwcbCiMPcwPyRIsIswOLDbMJWwp7C/MMIwtTAfMWewGLFSMFMwRrBfsBsx5TBpsKmwmLAMErQk"
  "eCeGJIGmECoulF8mfaANp94xI6qaJ18dep1KIoIjuyyip38mpad/JKYmpCYyqtKtqyJEqACcEKENEWAkpLGRsdcw"
  "u7FDsH4v4zCgsVYxFDHQJ6evwzBHsSExcLE+sfcuBDGrMN4wgrFMsc8vRTIOr1Cx3DDMMC+xCLFesWky36Qwr6Iu"
  "IS6lL2CoszE="
)


def load_v2_half_lr_weights() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Unpacks the embedded `2,384 B` FP16 weights into `(w1, b1, w2, b2)` float32 arrays."""
  raw = np.frombuffer(base64.b64decode(_V2_HALF_LR_FP16_B64), dtype="<f2").astype(np.float32)
  if raw.size != 1192:
    raise RuntimeError(f"Corrupt embedded TSR weights payload: expected 1192 params, got {raw.size}")
  w1 = raw[0:896].reshape(32, 28).copy()
  b1 = raw[896:928].reshape(32).copy()
  w2 = raw[928:1184].reshape(8, 32).copy()
  b2 = raw[1184:1192].reshape(8).copy()
  return w1, b1, w2, b2
