# JavaScript, Excel and open data

## JavaScript (browser, Node 18+, Deno, Bun)

The client is a single ES module served by the API itself, so there is nothing to install.

```js
import { RoughCV } from "https://roughcv.onrender.com/roughcv.js";

const rc = new RoughCV({ apiKey: "YOUR_KEY" });

// AI rough Bergomi smile with 95% bands (strikes relative to S0 = 1)
const smile = await rc.instantRoughBergomi({
  H: 0.1, eta: 1.9, rho: -0.9, xi: 0.04, T: 0.5, strikes: [0.9, 1.0, 1.1],
});
console.log(smile.iv, smile.iv_low, smile.iv_high);

// Calibrate to your own quotes (at least 4)
const fit = await rc.calibrateRoughBergomi({ quotes: [
  { T: 0.25, K: 0.9, iv: 0.24 }, { T: 0.25, K: 1.0, iv: 0.19 }, { T: 0.25, K: 1.1, iv: 0.16 },
  { T: 0.5, K: 0.9, iv: 0.22 },  { T: 0.5, K: 1.0, iv: 0.19 },  { T: 0.5, K: 1.1, iv: 0.17 },
] });
```

Every endpoint has a method named after its path (`instantSabr`, `calibrateHeston`, `priceAmerican`, ...).
`rc.demoInstantSmile({...})` works without a key (rate limited). Errors throw `RoughCVError` with
`status` and `detail`. The API sends CORS headers, so the client works from any web page; keep your key
out of public pages and call the API from your own server there.

## Excel (Power Query, no add-in)

Excel's `WEBSERVICE` function can only send GET requests, so use Power Query:
**Data > Get Data > From Other Sources > Blank Query > Advanced Editor**, paste, replace the key, then
**Close & Load**. Refresh with **Data > Refresh All**.

```powerquery
let
    Key     = "YOUR_KEY",
    Body    = [H = 0.1, eta = 1.9, rho = -0.9, xi = 0.04, T = 0.5,
               strikes = {0.8, 0.9, 1.0, 1.1, 1.2}],
    Source  = Json.Document(Web.Contents("https://roughcv.onrender.com",
                [RelativePath = "v1/instant/rough-bergomi",
                 Headers = [#"X-API-Key" = Key, #"Content-Type" = "application/json"],
                 Content = Json.FromValue(Body)])),
    Table   = Table.FromColumns(
                {Source[strikes], Source[iv], Source[iv_low], Source[iv_high]},
                {"strike", "iv", "iv_low_95", "iv_high_95"})
in
    Table
```

To drive the inputs from cells, name a cell (for example `H_cell`) and use
`Excel.CurrentWorkbook(){[Name="H_cell"]}[Content]{0}[Column1]` in place of `0.1`.
When Excel asks how to connect, choose **Anonymous**: the key travels in the header.

## Open data

* Daily fitted rough-volatility parameters (H with 95% interval, eta, rho, forward variance) for world
  indices, crypto and commodities:
  [rough_vol_params.csv](https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/dataset/rough_vol_params.csv).
  Only fitted parameters are published, never raw quotes.
* Daily AI accuracy check against exact pricers:
  [history.csv](https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/accuracy/history.csv),
  shown on the [live accuracy page](https://roughcv.onrender.com/accuracy).
