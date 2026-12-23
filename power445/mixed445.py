"""Both checkers use the same pricing scale, budget and h."""
import check_power,shared_power
def certify(row,data):
    if data[2] and type(data[2][0][1]) is list:
        return shared_power.certify(row,data)
    return check_power.certify(row,data)
