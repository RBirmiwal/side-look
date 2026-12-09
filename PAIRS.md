# SpaceNet 6 and the 8 March 2023 SICD

The only Capella open SICD whose box meets the SpaceNet 6 MAG-POL is the 8 March 2023 spotlight, collect `72aaa515-51c3-4322-8c42-fa882321e4a5`, product `CAPELLA_C08_SP_SICD_HH_20230308212807_20230308212831`. The MAG-POL is the August 2019 Rotterdam scene in [strip_catalog.csv](sar/output/strip_catalog.csv). A paired building needs both radars. This note is the overlap of the two footprints, then the 3DBAG buildings inside it. No labels were built. No release was made.

## The two SICD polygons

`GeoData.ImageCorners` was read with sarpy from the SICD XML in the NITF. There is no `ValidData` polygon. The STAC `geometry` is the same quadrilateral. Both are in EPSG:32631 below.

| source | area |
|---|---:|
| ImageCorners | 25,156,799 m² |
| STAC geometry | 25,159,243 m² |
| symmetric difference | 2,450 m² |

The four corners differ by 0.001 m, 0.046 m, 0.44 m, and 0.44 m. The overlap numbers below use ImageCorners. The STAC polygon gives 160,551 m² instead of 160,175 m².

## Valid MAG-POL

A strip is a candidate when its GeoTIFF bounds meet the ImageCorners polygon. Two do. `20190823094036_20190823094408` meets the rounded longitude/latitude box and does not meet the polygon, so it was not read.

Valid pixels are finite on all six bands. Nodata is NaN. A finite 0 dB pixel counts. Each strip was read from the public GeoTIFF, every row. Every valid row is one contiguous run: no holes. The valid area is the union of those 0.25 m pixel squares. The overlap is that union clipped to the ImageCorners polygon. The two pieces do not meet, so the union is the sum.

| strip | date | heading | look | incidence | rectangle ∩ footprint | valid ∩ footprint |
|---|---|---:|---:|---:|---:|---:|
| `20190804125251_20190804125541` | 2019-08-04 | 90.21° | 180.21° | 33.73° | 199,408 m² | 149,301 m² |
| `20190823083559_20190823083940` | 2019-08-23 | 270.48° | 0.48° | 34.46° | 13,078 m² | 10,874 m² |
| union | | | | | 212,486 m² | **160,175 m²** |

Look is perpendicular to the fitted flight line, on `collect.radar.pointing` (`right` on both). Heading 90° is eastbound, so a right look is south. Heading 270° is westbound, so a right look is north. Incidence is `collect.image.center_pixel.incidence_angle`, from vertical. The SpaceNet orientation flag is the other way on these two strips, as on the rest of the scene.

The 4 August strip is the larger piece, on the A15 at the east edge of the Botlek. The 23 August strip is a sliver about 60 m wide at Vlaardingen-West. The picture is the SICD outline, the valid swaths, and the overlap.

![SICD footprint, MAG-POL valid data, and the 160,175 m² overlap.](sar/output/pairs/overlap.png)

## Buildings

3DBAG v20250903. The tile index has two tiles over the overlap, `7/256/496` and `8/264/512`, and no finer tile. Footprints are the `pand` layer, EPSG:7415. Roof 70p and roof max are the maximum `b3_h_70p` and `b3_h_max` in `lod22_2d` for that pand. Height is roof 70p minus `b3_h_maaiveld`. Area is the footprint in EPSG:32631.

A candidate must lie fully inside the overlap, with 40 m to spare on every side: the footprint is inside the overlap eroded by 40 m. That core is 91,457 m². It is only the Botlek piece. The Vlaardingen sliver disappears.

21 footprints meet the overlap. 6 are fully inside. None has 40 m to spare. The largest spare is 10.3 m. The core contains no pand. There are not 3 candidates, so the SICD image, the AHN, and the point cloud were not packed, and there is no `pairs-pilot` release.

Sorted by height. Each is covered by one strip. None was built in 2019 or later. One footprint that only crosses the edge, `NL.IMBAG.Pand.0599100100020183`, is 2019 and 10.8 m². It is not in the table.

| pand | area m² | ground | roof 70p | roof max | height | year | strips | spare |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NL.IMBAG.Pand.0622100000056475` | 180.2 | −1.59 | 12.46 | 12.48 | 14.06 | 1963 | 1 (23 Aug) | 2.64 m |
| `NL.IMBAG.Pand.0622100000056903` | 167.8 | −1.60 | 9.73 | 9.82 | 11.33 | 1962 | 1 (23 Aug) | 3.33 m |
| `NL.IMBAG.Pand.0622100000056904` | 165.6 | −1.56 | 9.74 | 9.83 | 11.30 | 1962 | 1 (23 Aug) | 6.96 m |
| `NL.IMBAG.Pand.0622100000056905` | 169.8 | −1.63 | 9.54 | 9.58 | 11.18 | 1962 | 1 (23 Aug) | 10.29 m |
| `NL.IMBAG.Pand.0622100000057197` | 108.9 | −1.50 | 7.02 | 7.04 | 8.52 | 2000 | 1 (23 Aug) | 3.30 m |
| `NL.IMBAG.Pand.0599100010036747` | 20.8 | 4.50 | 6.62 | 6.62 | 2.12 | 1983 | 1 (4 Aug) | 2.09 m |
