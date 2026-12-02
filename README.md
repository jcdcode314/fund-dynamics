# Venture Fund Economics Lab

Fund formation · GP sustainability · LP returns

Explore venture fund economics with an interactive commitment model, operating budget, and LP waterfall. Use the lab to test whether a fund can reach its target, whether recurring fees can sustain the management company, and how much reaches limited partners at liquidation. [jcdcode314/fund-dynamics](https://github.com/jcdcode314/fund-dynamics)

## Run locally

Reuse the existing checkout when available. From a new checkout, run these commands with Python 3.12.

```sh
git clone https://github.com/jcdcode314/fund-dynamics.git
cd fund-dynamics
python -m pip install -r requirements.txt
python app.py --self-test
python -m streamlit run app.py
```

The three application files live directly in `fund-dynamics/`.

- `app.py` contains the pure calculation engine, Streamlit views, contextual guide, exports, styling, and executable checks.
- `requirements.txt` pins the five packages imported by the app.
- `README.md` documents usage, formulas, verification, and deployment.

To apply the lab palette to the native widgets as well as the cards and charts, launch Streamlit with its theme flags.

```sh
python -m streamlit run app.py --theme.base light \
  --theme.primaryColor '#2468B1' --theme.backgroundColor '#F7F3EB' \
  --theme.secondaryBackgroundColor '#FFFCF7' --theme.textColor '#252A34'
```

## Work with a scenario

| View | What it shows |
| --- | --- |
| Overview | The live fund snapshot, four key metrics, allocation of commitments, annual fee and operating cost schedule, and up to three prioritized diagnostics. |
| Compare | Changed assumptions and outcomes against the latest saved baseline. A baseline is an independent session snapshot. Reset restores the defaults and keeps that snapshot available. |
| Deep dive | Fundraising capacity, GP operating economics and break-even, portfolio allocation, LP returns and the waterfall, or a sensitivity grid. |
| Learn | A searchable parameter guide and glossary, model conventions, sources, and an executable model-validation panel. |

The **Lumi clarity guide** follows assumption edits by default. Choose a topic or use **Explain** to pin it. Editable topics offer a calculated experiment using one independent assumption. **Preview** exposes **Apply preview**. **Undo last edit** restores the prior live scenario. Derived topics link to their drivers. The guide contains curated educational content and uses the same engine as the dashboard.

The **Precise entries** group pairs the main sliders with exact inputs. Sliders can show an approximate position for an amount entered at finer precision. A deliberate slider move selects a new value. Use **Compact layout** in the sidebar to stack results and the guide on intermediate-size windows. Native Streamlit controls and navigation follow the selected Streamlit theme. Warm cards, distinct chart lines, and direct labels carry the design concept into the live app.

**Return presets** set gross portfolio MOIC to 1.0×, 2.5×, or 4.0×. **Target presets** set the target to $10M, $25M, $50M, $100M, $250M, or $500M and select target-fund mode. Each preset’s actual changes appear under **Last edit**. The design walkthrough loads a complete illustrative scenario. These scenarios have no assigned probabilities.

## Assumptions and ranges

All monetary inputs and calculations use USD. Rates are stored as fractions. In target mode the model derives average commitment from the target, GP share, and modeled LP count. In LP-driven mode the chosen average and LP count drive total commitments.

| Input | Minimum | Default | Maximum |
| --- | ---: | ---: | ---: |
| LP count | 1 | 40 | 99 |
| Target fund size | $1M | $20M | $500M |
| Average LP commitment in LP-driven mode | $25K | $500K | $10M |
| Benchmark LP commitment | $25K | $500K | $10M |
| GP commitment share | 0% | 0% | 10% |
| Initial management fee | 0% | 2% | 4% |
| Later management fee | 0% | 1% | 3% |
| Carried interest | 0% | 20% | 35% |
| Initial annual GP operating costs | $50K | $350K | $10M |
| GP operating cost inflation | 0% | 3% | 10% |
| Starting GP operating cash | $0 | $0 | Open |
| Initial annual fund expenses | $0 | $100K | $5M |
| One-time organizational expenses | $0 | $0 | $1M |
| Fund expense inflation | 0% | 0% | 10% |
| Fund life | 5 years | 10 years | 15 years |
| Investment period | 2 years | 5 years | The smaller of 7 years and fund life |
| Assumed gross portfolio MOIC | 0× | 2.5× | 10× |
| Follow-on allocation | 0% | 40% | 70% |
| Target portfolio company count | 5 | 20 | 100 |
| Optional initial check benchmark | $0.01 | Off, $500K when enabled | Open |
| LP preferred return hurdle | 0% | 0% | 12% |

Simple mode uses the single GP cost input. Detailed mode uses the sum of partner and employee compensation, benefits and payroll, office and technology, research and diligence, travel and sourcing, portfolio support, and fundraising and marketing. The sum must fit the $50K–$10M initial range. Later inflation can take annual costs beyond the initial maximum. When fund life drops below the chosen investment period, the app shortens the period and flags the linked edit.

### $50M design walkthrough

In the sidebar, open **Scenario presets** and select **Load design walkthrough**. It uses 50 modeled LPs, a $1M LP planning benchmark, $750K annual GP operating costs, and zero GP cost inflation. Other assumptions use the default terms above. The original $20M scenario remains the reset default.

| Outcome | Walkthrough | Change only the initial fee to 2.50% |
| --- | ---: | ---: |
| Investable capital | $41.50M | $40.25M |
| Year 1 GP operating profit | +$250K | +$500K |
| Lifetime management fees | $7.50M | $8.75M |
| Net LP distributions | $93.00M | $90.50M |
| Net LP multiple | 1.86× | 1.81× |

The base case has $1M in fund expenses and $103.75M in gross proceeds. The waterfall assigns $10.75M to carry. LP IRR is approximately 9.4875% under the modeled call schedule. On the operating side, Years 1–5 each earn $250K and Years 6–10 each lose $250K. Retaining the early surpluses covers the later deficits at the model's annual resolution.

## Calculation reference

### Fundraising and expenses

Let `F` be total commitments, `L` LP commitments, `G` GP commitment, `g` the GP fraction, `n` the actual modeled LP count, `a` the average commitment, and `b` the benchmark.

- Target mode uses `G = F × g`, `L = F − G`, and `a = L ÷ n`. LP-driven mode uses `L = n × a`, `F = L ÷ (1 − g)`, and `G = F − L`.
- The required number at the benchmark is `ceil(L ÷ b)`. The LP capital capacity is `99 × b` and the planning gap is `max(0, L − 99 × b)`. The app shows the full derived count, fund size, and average when they exceed an input range. The 99-LP number is a scenario planning constraint. Applicable investor-count and eligibility rules depend on the offering. [SEC private funds overview](https://www.sec.gov/resources-small-businesses/capital-raising-building-blocks/private-funds)
- Let `T` be fund life and `J` the investment period. Annual fees are `L × initial fee` through Year `J` and `L × later fee` afterward. Both periods use original LP commitments as the simplified fee base.
- Year `t` GP operating costs are `initial GP cost × (1 + GP inflation)^(t − 1)`. Recurring fund costs follow the analogous fund inflation rate. Add organizational costs once in Year 1.
- With lifetime fees `M` and fund expenses `E`, investment capital is `D = F − M − E`. The management company pays its own operating costs from fees and other cash available to it. Only the fund’s fees and fund-borne expenses enter `D`.
- Negative `D` produces a shortfall and suppresses investor cash flows and the waterfall. Balances within $0.00001 of zero are treated as zero. At zero deployable capital, investor distributions and net LP MOIC equal zero. IRR and gross realized MOIC are undefined.

### Portfolio and annual capital calls

- Initial allocation is `D × (1 − reserve share)`. Follow-ons receive the remainder. Average first checks and average total capital per company use the target company count. Benchmark capacity is the integer floor of initial allocation divided by the benchmark check.
- Gross portfolio exits are `P = D × assumed gross MOIC`. Company count and reserves affect the construction figures. Gross MOIC is a separate assumption.
- Fees use LP commitments alone. The LP share of non-fee flows is `qL = (L − M) ÷ (F − M)` and the GP share is `qG = G ÷ (F − M)`. This allocates non-fee calls and proceeds consistently with the capital available from each party after fees.
- Portfolio deployment is `D ÷ J` each year during the investment period. The annual LP call is `annual fee + qL × (annual deployment + annual fund expense)`. The GP call is `qG × (annual deployment + annual fund expense)`. Feasible LP and GP calls sum to their respective commitments.

### Whole-fund waterfall and return metrics

At the end of Year `T` after the final call, GP investment proceeds are `qG × P` and LP gross proceeds are `qL × P`. The waterfall distributes the LP portion in this order.

1. Return LP contributions up to available LP proceeds.
2. Pay accrued preference up to available remaining proceeds. With hurdle `h`, accrual is the sum of `LP call in Year t × [(1 + h)^(T − t) − 1]`. The base includes calls for fees and expenses. The final-year call accrues zero preference.
3. Split eligible residual `max(0, LP gross proceeds − L − accrued preference)`. Carry equals the carry rate times that residual. LPs receive the remainder. The simplified waterfall uses zero catch-up.

Net LP distributions equal LP gross proceeds less carry. Net LP MOIC equals net LP distributions divided by LP commitments. Divide net LP distributions by the modeled LP count for average distributions and subtract average LP contributions to find average profit. LP capital recovery requires gross portfolio MOIC of `L ÷ (qL × D)` when that denominator is positive. Net LP IRR uses NumPy Financial on the Year 0 zero, negative annual LP calls, and terminal distributions added after the final call. It is undefined when the modeled series has no valid finite IRR. At liquidation DPI and TVPI equal net LP MOIC and RVPI is zero. [ILPA Principles 3.0](https://ilpa.org/wp-content/uploads/2019/06/ILPA-Principles-3.0_2019.pdf)

### GP operating break-even and liquidity

- Annual operating profit is fee revenue less GP operating costs. Operating margin divides that profit by fee revenue when revenue is positive. Coverage divides fee revenue by operating costs when costs are positive.
- Operating balances retain cumulative profit and begin with the selected opening cash. The additional cash requirement is the magnitude of the lowest negative balance, including Year 0. Annual deficits, cumulative losses, and extra cash needs can differ.
- Year 1 break-even LP commitments are `initial GP cost ÷ initial fee rate`. Divide that amount by `1 − g` for the total fund requirement. The Year 1 fee needed at current LP commitments is `initial GP cost ÷ L`.
- Let `A` be the sum of all GP inflation factors and `B = J × initial fee + (T − J) × later fee`. Lifetime break-even fund size is `initial GP cost × A ÷ [(1 − g) × B]`. The maximum initial GP budget for lifetime break-even is `L × B ÷ A`.
- The most the initial GP budget can be without an annual loss is the minimum annual fee divided by that year's individual inflation factor, evaluated across all years. The Year 1 supported budget equals Year 1 fee revenue. Fee-funded break-even is unavailable when its fee denominator is zero.
- GP investment profit equals GP investment distributions less GP contributed capital. Total GP economic profit adds lifetime GP operating profit, carry, and GP investment profit. This is aggregated sponsor economics. Recurring coverage uses operating revenue and costs alone.

### Sensitivities and model scope

Size-based grids evaluate each cell in target mode with the selected LP count and GP share, recomputing the average commitment. The GP cost study directly varies the total initial GP budget. The other independent assumptions stay fixed within each sweep. Infeasible cells are marked in the charts and tables. For signed operating profit, the crimson–ivory–teal scale is centered at zero. A break-even contour appears where the selected grid spans zero.

The model calls all feasible commitments, deploys evenly, and liquidates once at the end. Actual agreements may apply different fee bases, catch-ups, clawbacks, expense allocations, or distribution timing. Short-term liquidity, interim exits and valuation, leverage, recycling, taxes, subscription credit, company-level dilution, and strategy capacity are outside the calculation. [ILPA Principles 3.0](https://ilpa.org/wp-content/uploads/2019/06/ILPA-Principles-3.0_2019.pdf)

## Exports

Use **Export** for assumptions, annual cash flows, financial metrics, baseline comparisons once a baseline exists, and a plain-text summary. The menu generates downloads when opened. Assumptions and summaries report the active modeled values for derived commitments and detailed GP costs. CSVs use machine-readable values and units and mark absent values as `NA`. Rates are fractions and rate differences are percentage points. Relative differences use `(current − baseline) ÷ baseline` with positive baselines. Exports show the model version and actual export date in America/Chicago. The plain-text summary includes the selected guide topic and current diagnostics.

## Verification and design

Built on December 1, 2026 with Codex from the supplied build brief. Its internal revision is 3.1 and its attachment filename is `Venture_Fund_Economics_Lab_Codex_Prompt_v4.txt`.

Tested with Python 3.12.14, Streamlit 1.55.0, pandas 2.3.3, NumPy 2.3.5, NumPy Financial 1.0.0, and Plotly 6.5.2. `python app.py --self-test` executes 16 named checks covering both fundraising modes, reconciled calls and distributions, whole-check capacity, the walkthrough, and preview and export data. The app can run the same checks under **Learn → Model validation**.

Streamlit tests cover precise inputs, dependent ranges, guide tracking, detailed budgets, reset, and all sensitivity views. Chromium checks cover the desktop walkthrough, keyboard slider input, baseline and preview controls, all five downloads, and layout widths of 360, 390, and 768 pixels. The app inherits theme text colors for headings and the footer. The preview table retains its own high-contrast surface.

Ocean blue marks investments and primary accents. Amber marks fees, plum marks expenses in their respective charts, teal marks positive results, and crimson marks deficits. Ivory and soft white frame ink text. Labels, markers, line patterns, and equivalent tables convey the chart values. The three-file implementation uses app-scoped HTML and CSS with native Streamlit widgets. Widget colors and spacing follow Streamlit's theme, and the layout reflows as the viewport narrows. [Streamlit theming](https://docs.streamlit.io/develop/concepts/configuration/theming) · [WCAG use of color](https://www.w3.org/WAI/WCAG22/Understanding/use-of-color.html) · [WCAG text contrast](https://www.w3.org/WAI/WCAG22/Understanding/contrast-minimum.html) · [WCAG non-text contrast](https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast.html)

Widget callbacks reconcile the model's canonical assumptions before updating the displayed controls. App-owned HTML uses escaped dynamic values. Streamlit needs no additional configuration file to run the lab. [Streamlit session state](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state) · [Supported in-script settings](https://docs.streamlit.io/develop/api-reference/configuration/st.set_option) · [Streamlit HTML](https://docs.streamlit.io/develop/api-reference/text/st.html)

## Streamlit Community Cloud

When the completed application files are committed to the branch you want to deploy, choose **Create app** and select the existing GitHub repository in Streamlit Community Cloud.

| Setting | Value |
| --- | --- |
| Repository | `jcdcode314/fund-dynamics` |
| Branch | `main` after the completed app lands there. For a branch preview, select the branch that contains the app. |
| Main file path | `app.py` |
| Dependency file | `requirements.txt` at the repository root |
| Python version | Select 3.12 in **Advanced settings** when offered |
| Hosted app | [fund-dynamics.streamlit.app](https://fund-dynamics.streamlit.app/) |

Use **Deploy**, then check the deployment log and use the actual URL shown by Streamlit. Verify the walkthrough, preview, and downloads on the running deployment. [Streamlit Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

Illustrative financial scenario model; not investment, legal, tax, or accounting advice.
