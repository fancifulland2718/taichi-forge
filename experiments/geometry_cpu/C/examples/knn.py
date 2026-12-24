from runtime_c import init
from g1.inputs import make_case
from g1.reference import verify
from g1.forge import knn, scan
from g1 import native


def main():
    env = init()
    print(env["arch"], env["readback"])
    for family in ("regular", "hard"):
        points, queries = make_case(1024, family, 17)
        for implementation in (scan, knn, native.knn):
            result = implementation(points, queries)
            report = verify(points, queries, result, require_lex=True)
            print(family, implementation.__module__, implementation.__name__, report)
            assert report["valid"]


if __name__ == "__main__":
    main()
