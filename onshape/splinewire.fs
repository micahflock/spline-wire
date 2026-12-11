FeatureScript 1890;
import(path : "onshape/std/geometry.fs", version : "1890.0");

// splinewire curve: a custom feature for Onshape. It draws a curve measured with
// splinewire into a new sketch: a fitted spline through the points, broken into
// pieces at sharp corners, as the Fusion add-in's Paste from splinewire does
// (fusion/splinewire/sketch.py).
//
// Workflow: Copy points on splinewire.com, then in a Part Studio the splinewire
// curve button, a plane, the Points box, Ctrl+V (Cmd+V), OK. The points live in
// the feature: edit it and paste again to replace the curve.
//
// The Points box reads what Copy points puts on the clipboard (splinewire/output.py
// points_tsv, web/src/relay/messages.ts pointsTsv) by the rules of
// fusion/splinewire/curvedata.py parse_table: one point per line, two or three
// numbers separated by tabs, commas, semicolons or spaces; other lines (a header)
// skipped; mm unless the header names cm or in; a third column headed "corner"
// marks sharp corners with 1, any other third number is a z value and ignored.
// Onshape's text box is one line, so a browser may turn the line breaks into
// spaces; then the header's column count (two, or three with "corner") splits the
// numbers into points. Pasted with no header and no line breaks, the numbers are
// read in pairs. docs/cad-targets.md, Onshape, has the design and what is still
// to check in a real Onshape.
//
// MIT licence, like the rest of splinewire outside models/.

/** A number as Copy points writes one, and as the add-in's float() reads one: sign, decimals, exponent. */
const SPLINEWIRE_NUMBER = "[-+]?([0-9]+\\.?[0-9]*|\\.[0-9]+)([eE][-+]?[0-9]+)?";

annotation { "Feature Type Name" : "splinewire curve",
        "Feature Type Description" : "A curve measured with splinewire: paste its points (Copy points on splinewire.com).",
        "Filter Selector" : ["splinewire", "curve"] }
export const splinewireCurve = defineFeature(function(context is Context, id is Id, definition is map)
    precondition
    {
        annotation { "Name" : "Sketch plane", "Filter" : EntityType.FACE && GeometryType.PLANE, "MaxNumberOfPicks" : 1 }
        definition.plane is Query;

        annotation { "Name" : "Points (paste from Copy points)", "Default" : "" }
        definition.points is string;
    }
    {
        if (isQueryEmpty(context, definition.plane))
            throw regenError("Pick a plane or a flat face to put the curve on.", ["plane"]);
        const table = splinewireTable(definition.points);
        var sketch = newSketch(context, id + "sketch", { "sketchPlane" : definition.plane });
        splinewireDraw(sketch, table.points, table.corners);
        skSolve(sketch);
    });

/**
 * The points (mm, as 2D vectors with units) and the indices of the sharp corners in a pasted table.
 * Throws a regenError on the Points box when it holds fewer than two points.
 */
export function splinewireTable(text is string) returns map
{
    var scale = 1;               // mm per unit
    var columns = 2;             // from the header, used when the line breaks are gone
    var cornerColumn = false;
    var rows = [];               // each [x, y] or [x, y, third], in the table's units
    const lines = splitByRegexp(text, "\r\n|\r|\n");
    for (var line in lines)
    {
        const fields = splinewireFields(line);
        const values = splinewireNumbers(fields);
        if (values != undefined && size(values) >= 2 && size(values) <= 3)
        {
            rows = append(rows, values);
            continue;
        }
        if (values != undefined && size(values) > 3 && size(lines) == 1)
        {
            // One line holding the whole table: its line breaks were lost in the paste.
            for (var i = 0; i + columns <= size(values); i += columns)
                rows = append(rows, subArray(values, i, i + columns));
            continue;
        }
        if (size(rows) > 0)
            continue;            // text after the points: ignored, as the add-in does
        // A header, perhaps followed by the numbers on the same line (line breaks lost).
        var header = [];
        var first = -1;
        for (var i = 0; i < size(fields); i += 1)
        {
            if (match(fields[i], SPLINEWIRE_NUMBER).hasMatch)
            {
                first = i;
                break;
            }
            header = append(header, fields[i]);
        }
        const unit = splinewireUnit(header);
        if (unit != undefined)
            scale = unit;
        if (size(header) == 3 && match(header[2], "[cC][oO][rR][nN][eE][rR]").hasMatch)
            cornerColumn = true;
        if (size(header) == 2 || size(header) == 3)
            columns = size(header);
        if (first >= 0 && size(lines) == 1)
        {
            const rest = splinewireNumbers(subArray(fields, first));
            if (rest == undefined)
                throw regenError("The Points box has words among its numbers. Paste only what Copy points copies.", ["points"]);
            for (var i = 0; i + columns <= size(rest); i += columns)
                rows = append(rows, subArray(rest, i, i + columns));
        }
    }
    var points = [];
    var corners = [];
    for (var row in rows)
    {
        if (cornerColumn && size(row) == 3 && row[2] == 1)
            corners = append(corners, size(points));
        points = append(points, vector(row[0] * scale, row[1] * scale) * millimeter);
    }
    if (size(points) < 2)
        throw regenError("No points yet. On splinewire.com, select a curve, click Copy points, then paste into this box.", ["points"]);
    var inner = [];
    for (var i in corners)
    {
        if (i > 0 && i < size(points) - 1)
            inner = append(inner, i);
    }
    return { "points" : points, "corners" : inner };
}

/** The fields of one line: split at tabs, commas, semicolons and spaces, empty ones dropped. */
function splinewireFields(line is string) returns array
{
    var fields = [];
    for (var f in splitByRegexp(line, "[\t,; ]+"))
    {
        if (f != "")
            fields = append(fields, f);
    }
    return fields;
}

/** The fields as numbers, or undefined if any is not one. */
function splinewireNumbers(fields is array)
{
    if (size(fields) == 0)
        return undefined;
    var values = [];
    for (var f in fields)
    {
        if (!match(f, SPLINEWIRE_NUMBER).hasMatch)
            return undefined;
        values = append(values, stringToNumber(f));
    }
    return values;
}

/** mm per unit if the header names one ("x_mm", "X (in)", "inches"); mm or cm win over "in", also a word. */
function splinewireUnit(header is array)
{
    var named = {};
    for (var field in header)
    {
        for (var word in splitByRegexp(field, "[^A-Za-z]+"))
        {
            if (match(word, "[mM][mM]").hasMatch)
                named.mm = true;
            else if (match(word, "[cC][mM]").hasMatch)
                named.cm = true;
            else if (match(word, "[iI][nN]|[iI][nN][cC][hH]|[iI][nN][cC][hH][eE][sS]").hasMatch)
                named.inch = true;
        }
    }
    if (named.mm == true)
        return 1;
    if (named.cm == true)
        return 10;
    if (named.inch == true)
        return 25.4;
    return undefined;
}

/**
 * The curve into the sketch: one fitted spline through the points, or with sharp corners one piece
 * per stretch between them (a line where a stretch is two points), each starting where the last ended.
 */
export function splinewireDraw(sketch is Sketch, points is array, corners is array)
{
    var bounds = concatenateArrays([[0], corners, [size(points) - 1]]);
    for (var k = 0; k + 1 < size(bounds); k += 1)
    {
        const a = bounds[k];
        const b = bounds[k + 1];
        if (b - a == 1)
            skLineSegment(sketch, "line" ~ k, { "start" : points[a], "end" : points[b] });
        else
            skFitSpline(sketch, "spline" ~ k, { "points" : subArray(points, a, b + 1) });
    }
}
