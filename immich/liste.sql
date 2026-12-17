-- Je benannter Immich-Person bis zu 20 gut sichtbare Gesichter, bevorzugt aus den letzten 3 Jahren.
-- Aufruf (Ausgabe tabulatorgetrennt: Name, Pfad, Bildbreite, -höhe, Box x1 y1 x2 y2):
--   docker exec -i immich_postgres psql -U postgres -d immich -At -F$'\t' < liste.sql > liste.tsv
with x as (
 select p.name, a."originalPath" pth, f."imageWidth" w, f."imageHeight" h,
        f."boundingBoxX1" x1, f."boundingBoxY1" y1, f."boundingBoxX2" x2, f."boundingBoxY2" y2,
        row_number() over (partition by p.name
          order by (a."localDateTime" > now() - interval '3 years') desc,
                   ((f."boundingBoxX2" - f."boundingBoxX1")::float / greatest(f."imageWidth", 1)) desc) rn
 from person p
 join asset_face f on f."personGroupId" = p."personGroupId" and f."deletedAt" is null and f."isVisible"
 join asset a on a.id = f."assetId" and a."deletedAt" is null and a.type = 'IMAGE'
 where p.name <> '' and not p."isHidden"
   and lower(a."originalPath") ~ '\.(jpe?g|png)$'
   and (f."boundingBoxX2" - f."boundingBoxX1") > 0.08 * f."imageWidth")
select name, pth, w, h, x1, y1, x2, y2 from x where rn <= 20 order by name, rn;
