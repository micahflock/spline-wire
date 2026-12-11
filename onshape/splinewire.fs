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
// marks sharp corners with 1, any other third number is a z value and ignored; a
// point at the same place as the one before it dropped; at most 2000 points, each
// within 100 m of the origin; a byte-order mark ignored.
//
// Onshape's text box is one line, so a browser may turn the line breaks into
// spaces, or drop them, so that the last number of a row runs into the first of
// the next ("2.00003.0000", and "corner1.0000" after the header). Copy points
// writes every coordinate with four decimals and a corner as 0 or 1, which is
// what tells them apart; the header's columns (two, or three with "corner") say
// how many numbers make a point. Pasted with no header and no line breaks, the
// numbers are read in pairs. docs/cad-targets.md, Onshape, has the design and
// what is still to check in a real Onshape.
//
// MIT licence, like the rest of splinewire outside models/.

/** A number as Copy points writes one, and as the add-in's float() reads one: sign, decimals, exponent. */
const SPLINEWIRE_NUMBER = "[-+]?([0-9]+\\.?[0-9]*|\\.[0-9]+)([eE][-+]?[0-9]+)?";
/** A coordinate as Copy points writes it, with four decimals: how numbers run together are told apart. */
const SPLINEWIRE_FIXED = "[-+]?[0-9]+\\.[0-9]{4}";
/** The add-ins' limits (curvedata.py MAX_POINTS, MAX_COORD_MM). */
const SPLINEWIRE_MAX_POINTS = 2000;
const SPLINEWIRE_MAX_MM = 1e5;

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
 * Throws a regenError on the Points box when it holds fewer than two points, or what no add-in takes.
 */
export function splinewireTable(text is string) returns map
{
    var lines = [];
    for (var line in splitByRegexp(text, "\r\n|\r|\n"))
    {
        if (size(splinewireFields(line)) > 0)
            lines = append(lines, line);
    }
    var head = { "scale" : 1, "corner" : false, "columns" : 2 };
    var rows = [];               // each [x, y] or [x, y, third], in the table's units
    if (size(lines) == 1)
    {
        const one = splinewireOneLine(splinewireFields(lines[0]));
        head = one.head;
        rows = one.rows;
    }
    else
    {
        for (var line in lines)
        {
            const fields = splinewireFields(line);
            const values = splinewireNumbers(fields);
            if (values != undefined && size(values) >= 2 && size(values) <= 3)
                rows = append(rows, values);
            else if (size(rows) == 0)
                head = splinewireHeader(fields, head);   // text after the points is ignored, as the add-in does
        }
    }
    return splinewirePoints(rows, head);
}

/**
 * A header line's units, and whether its last column is "corner"; with the columns' names, how many
 * numbers make a point when the line breaks are lost (two, unless the header names three columns).
 */
function splinewireHeader(fields is array, head is map) returns map
{
    var out = head;
    const unit = splinewireUnit(fields);
    if (unit != undefined)
        out.scale = unit;
    if (size(fields) > 0 && match(fields[size(fields) - 1], "[cC][oO][rR][nN][eE][rR]").hasMatch)
    {
        out.corner = true;
        out.columns = 3;
    }
    else if ((size(fields) == 2 || size(fields) == 3) && splinewireWords(fields))
        out.columns = size(fields);   // "x y z"; not "curve 1 (in)", whose 1 is no column
    return out;
}

/** Whether none of the fields is a number. */
function splinewireWords(fields is array) returns boolean
{
    for (var f in fields)
    {
        if (match(f, SPLINEWIRE_NUMBER).hasMatch)
            return false;
    }
    return true;
}

/**
 * A table on one line: its line breaks turned into spaces or dropped in the paste. Returns the
 * header's reading and the rows, numbers that ran together taken apart.
 */
function splinewireOneLine(fields is array) returns map
{
    // Where the numbers start: at the first field holding a number with four decimals, so that a
    // number in the header ("curve 1 (in)") stays in it, and a header word run into the first
    // number ("corner1.0000") is split off; with no such number, at the first number.
    var start = -1;
    var glued = "";
    var first = "";
    for (var i = 0; i < size(fields); i += 1)
    {
        const m = match(fields[i], "(.*?)(" ~ SPLINEWIRE_FIXED ~ ".*)");
        if (m.hasMatch)
        {
            start = i;
            glued = m.captures[1];
            first = m.captures[2];
            break;
        }
    }
    if (start < 0)
    {
        for (var i = 0; i < size(fields); i += 1)
        {
            if (match(fields[i], SPLINEWIRE_NUMBER).hasMatch)
            {
                start = i;
                first = fields[i];
                break;
            }
        }
    }
    var header = subArray(fields, 0, start < 0 ? size(fields) : start);
    if (glued != "")
        header = append(header, glued);
    const head = splinewireHeader(header, { "scale" : 1, "corner" : false, "columns" : 2 });
    var rows = [];
    if (start < 0)
        return { "head" : head, "rows" : rows };

    var pending = subArray(fields, start);
    pending[0] = first;
    var row = [];
    var carry = "";              // what is left of a field after the number taken from its front
    var i = 0;
    while (i < size(pending) || carry != "")
    {
        var t = carry;
        if (carry == "")
        {
            t = pending[i];
            i += 1;
        }
        carry = "";
        if (head.corner && size(row) == 2)
        {
            // The corner column: 0 or 1, perhaps run into the next point's x ("03.0000").
            const c = match(t, "([01])(" ~ SPLINEWIRE_FIXED ~ ".*)");
            if (match(t, "[01]").hasMatch)
                row = append(row, stringToNumber(t));
            else if (c.hasMatch)
            {
                row = append(row, stringToNumber(c.captures[1]));
                carry = c.captures[2];
            }
            else if (match(t, SPLINEWIRE_NUMBER).hasMatch)
                row = append(row, stringToNumber(t));
            else
                throw regenError("The Points box has words among its numbers. Paste only what Copy points copies.", ["points"]);
        }
        else if (match(t, SPLINEWIRE_NUMBER).hasMatch)
            row = append(row, stringToNumber(t));
        else
        {
            // Two coordinates run together: the first ends four places after its point.
            const g = match(t, "(" ~ SPLINEWIRE_FIXED ~ ")([-+]?[0-9.].*)");
            if (!g.hasMatch)
                throw regenError("The Points box's numbers ran together (the line breaks were lost in the paste). " ~
                        "Copy the points on splinewire.com again and paste them, or paste in another browser.", ["points"]);
            row = append(row, stringToNumber(g.captures[1]));
            carry = g.captures[2];
        }
        if (size(row) == head.columns)
        {
            rows = append(rows, row);
            row = [];
        }
    }
    if (size(row) != 0)
        throw regenError("The Points box ends part way through a point. Copy the points on splinewire.com again.", ["points"]);
    return { "head" : head, "rows" : rows };
}

/** The rows as points in mm: checked as the add-ins check them, a repeated point dropped (its corner kept). */
function splinewirePoints(rows is array, head is map) returns map
{
    var points = [];             // [x, y] in mm, numbers
    var corners = [];
    for (var row in rows)
    {
        const x = row[0] * head.scale;
        const y = row[1] * head.scale;
        if (abs(x) > SPLINEWIRE_MAX_MM || abs(y) > SPLINEWIRE_MAX_MM)
            throw regenError("A point is more than 100 m from the origin: is it the table you meant to paste?", ["points"]);
        const corner = head.corner && size(row) == 3 && row[2] == 1;
        const n = size(points);
        if (n > 0 && points[n - 1][0] == x && points[n - 1][1] == y)
        {
            if (corner && (size(corners) == 0 || corners[size(corners) - 1] != n - 1))
                corners = append(corners, n - 1);
            continue;
        }
        if (n == SPLINEWIRE_MAX_POINTS)
            throw regenError("The Points box has more than 2000 points: paste a shorter curve.", ["points"]);
        if (corner)
            corners = append(corners, n);
        points = append(points, [x, y]);
    }
    if (size(points) < 2)
        throw regenError("No points yet. On splinewire.com, select a curve, click Copy points, then paste into this box.", ["points"]);
    var inner = [];
    for (var i in corners)
    {
        if (i > 0 && i < size(points) - 1)
            inner = append(inner, i);
    }
    var vectors = [];
    for (var p in points)
        vectors = append(vectors, vector(p[0], p[1]) * millimeter);
    return { "points" : vectors, "corners" : inner };
}

/** The fields of one line: split at tabs, commas, semicolons, spaces and a byte-order mark, empty ones dropped. */
function splinewireFields(line is string) returns array
{
    var fields = [];
    for (var f in splitByRegexp(line, "[\t,; \\uFEFF]+"))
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
