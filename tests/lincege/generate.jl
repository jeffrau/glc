import Pkg
Pkg.instantiate()
using Lincege
using JSON3

Base.pkgversion(Lincege) == v"1.0.0" || error("Expected Lincege 1.0.0")

# Specify the periodic edges explicitly, independently of GLC's neighbour search.
function lattice(name, n)
    x, y = [1, 0], [0, 1]
    square = [float(x), float(y)]
    triangular = [float(x), [0.5, sqrt(3)/2]]
    origin = [0.0, 0.0]

    if name == "square-bonds"
        # A horizontal and a vertical bond per cell. Only selected bonds are active.
        basis = [[origin, float(x)], [origin, float(y)]]
        links = [ExpansionBond([i, 1], [i, 2], [0, 0], 1) for i in 1:2]
        touch = [Bond(1, 1, x, 1), Bond(2, 2, y, 1)]
        append!(touch, [Bond(1, 2, d, 1) for d in ([0, 0], -y, x, x-y)])
        cell = ExpansionUnitCell(basis, square, links, touch, [[1, 1], [1, 1]])
        return WeakClusterExpansionLattice(n, cell)
    elseif name == "kagome-triangles"
        # Use Bravais coordinates here. In 1.0.0 the tiling label calculation
        # transposes the primitive matrix, so oblique Cartesian axes give five
        # translation labels for the three sites. Explicit links fix the graph.
        up = [origin, float(x), float(y)]
        links = [ExpansionBond([t, i], [t, j], [0, 0], 1)
                 for t in 1:2 for i in 1:2 for j in i+1:3]
        touch = [Bond(1, 2, d, 1) for d in ([0, 0], x, y)]
        cell = ExpansionUnitCell([up, -up], 2 * square, links, touch, [ones(Int, 3), ones(Int, 3)])
        return WeakClusterExpansionLattice(n, cell)
    elseif name == "kagome"
        basis = [origin, triangular[1]/2, triangular[2]/2]
        links = [Bond(1, 2, [0, 0], 1), Bond(2, 3, [0, 0], 1), Bond(3, 1, [0, 0], 1),
                 Bond(1, 2, -x, 1), Bond(1, 3, -y, 1), Bond(2, 3, x-y, 1)]
        cell = UnitCell(basis, triangular, links, [1, 1, 1])
    elseif name == "honeycomb"
        links = [Bond(1, 2, d, 1) for d in ([0, 0], -x, -y)]
        cell = UnitCell([origin, sum(triangular)/3], triangular, links, [1, 1])
    elseif name == "triangular"
        cell = UnitCell([origin], triangular, [Bond(1, 1, d, 1) for d in (x, y, x-y)], [1])
    elseif name == "cubic"
        axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        cell = UnitCell([zeros(3)], float.(axes), [Bond(1, 1, d, 1) for d in axes], [1])
    elseif name in ("square", "square-coloured")
        links = [Bond(1, 1, x, 1), Bond(1, 1, y, name == "square" ? 1 : 2)]
        cell = UnitCell([origin], square, links, [1])
    else
        error("Unknown lattice $name")
    end
    return SiteExpansionLattice(n, cell)
end

function generate(path, lat, n)
    translated = TranslationClusterSet(lat)
    # With one Julia worker, traverse depth first. Spawning a task per
    # branch below depth three retains many suspended tasks at large n.
    clusters_from_lattice!(translated, lat; spawn_depth=n)
    classes = IsomorphicClusterSet(lat)
    clusters_from_clusters!(classes, translated)
    expansion = Expansion(classes, lat, n)
    summation!(expansion, n)
    write_to_json(expansion, lat, classes, path)
    graphs = JSON3.read(read(path, String))
    # The standard graph export omits the uncontracted subtraction lists.
    data = (; graphs, children=expansion.subgraphs,
            translated=[count(c -> length(c) == k, translated) for k in 1:n])
    write(path, JSON3.write(data))
end

println("Julia $(VERSION), Lincege $(Base.pkgversion(Lincege))")
for arg in ARGS[2:end]
    name, order = split(arg, '=')
    n = parse(Int, order)
    generate(joinpath(ARGS[1], "$name.json"), lattice(name, n), n)
end
