# What does each field mean?

[Supplied data dictionary (PDF)](../data/real-estate-data-dictionary.pdf) · [CSV](../data/raw/real_estate.csv)

| Fields | Interpretation | Role |
|---|---|---|
| price | Recorded transaction price in USD | Target |
| year_sold | Transaction year | Date checks and temporal validation |
| property_tax, insurance | Monthly USD amounts | 2 numeric inputs |
| beds, baths | Bedroom and bathroom counts | 2 numeric inputs |
| sqft, lot_size | Living and lot areas in square feet | 2 numeric inputs |
| basement, year_built | Basement indicator and construction year | 2 numeric inputs |
| restaurants, groceries, nightlife, cafes, shopping, entertainment, sports | Local amenity counts by category | 7 numeric inputs |
| median_age, married, college_grad | Local median age and two percentages | 3 numeric inputs |
| num_schools | Local school count | 1 numeric input |
| exterior_walls, roof, property_type | Construction materials and home class | 3 categorical inputs |

Use local demographic values for the area, never individual buyer attributes. They may reflect geographic disparities. This demonstration has no fairness validation for lending or other decisions about people.

For annual tax of $5,304, enter 442. Verify the insurance period and coverage before converting a quote. An unavailable quote leaves a required field unknown.
