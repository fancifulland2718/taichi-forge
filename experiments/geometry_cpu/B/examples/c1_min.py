"""Run with the experiment replay driver."""
import json
from c1.data import make
from c1.forge import islands
from c1.reference import reference
from c1.validate import verify


def main():
    p=make(1024,"hard",17)
    r=islands(p.source)
    ev=verify(p,r,reference(p.source),islands(p.source,"sort"))
    print(json.dumps(ev))
    assert ev["ok"]


if __name__ == "__main__":
    main()
