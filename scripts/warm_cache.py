from datetime import date, timedelta

from tasks.t4_hotels import MAX_DAYS_AHEAD, get_rates, load_hotels

STAYS = [date(2027, 8, 15), date(2027, 9, 15), date(2027, 10, 15)]   
NIGHTS, GUESTS = 3, 2

hotels = load_hotels(live=False)
for check_in in STAYS:
    if check_in > date.today() + timedelta(days=MAX_DAYS_AHEAD):
        print(f"{check_in}: more than {MAX_DAYS_AHEAD} days ahead, Xotelo has no prices yet")
        continue
    priced = 0
    for i, key in enumerate(hotels["hotel_key"], 1):
        rates = get_rates(key, check_in, NIGHTS, live=True, guests=GUESTS)
        priced += rates.get("cheapest_price") is not None
        print(f"\r{check_in}: checked {i} of {len(hotels)} hotels, {priced} priced", end="", flush=True)
    print()