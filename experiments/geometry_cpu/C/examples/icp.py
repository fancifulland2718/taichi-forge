from runtime_c import init
from g7.inputs import make_case
from g7.solver import solve
from g7.reference import metrics


def main():
    env = init()
    print(env["arch"],env["readback"])
    for family in ("regular","hard"):
        scan = make_case(512,family,17)
        for engine in ("scipy","scan","native"):
            estimate = solve(scan.source,scan.target,engine=engine)
            report = metrics(scan,estimate)
            print(family,engine,report)
            assert report["reason"]=="converged" and report["rotation_rad"]<1.e-3
            assert report["translation"]<1.e-3 and report["correspondence_recall"]>.98


if __name__=="__main__":
    main()
