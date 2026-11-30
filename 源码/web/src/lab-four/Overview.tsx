import RegionalWorkbench from "./RegionalWorkbench";
import type { CourseLab } from "../types";

export default function Overview({ lab }: { lab: CourseLab }) {
  return <RegionalWorkbench lab={lab} moduleId="inference" />;
}
